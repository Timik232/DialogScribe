"""Background summary jobs (docs/design/summary-long-request-timeout.md, variant C).

Contract (owner's decision 2026-11-29: background, survives the proxy timeout
and the client going away, NOT auto-saved):
- POST /api/summary/jobs returns 202 + job id at once; the chain runs detached
- the job completes even though nobody polls
- GET /api/summary/jobs/{id} exposes status/progress/result for polling
- DELETE stops a running job between LLM calls (a cancel landing during the
  final call keeps the finished result)
- nothing lands in saved_transcriptions
- users only see their own jobs; unknown templates are rejected at creation
- finished jobs expire (TTL / per-user cap); busy server queues new jobs;
  a user holds at most MAX_ACTIVE_SUMMARY_JOBS_PER_USER queued/running jobs
"""

import asyncio
import threading
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from gigaam_transcriber.summarizer import SummaryContextError, SummaryIncompleteError
from tests.conftest import make_mock_user

TERMINAL = ("completed", "failed", "cancelled")


@pytest.mark.parametrize("total,expected", [(4, {"0", "2", "3", "4"}), (3, {"2", "3", "4"})])
def test_global_cap_counts_only_results_kept_per_user(monkeypatch, total, expected):
    from datetime import datetime, timedelta, timezone

    from gigaam_transcriber import summary_jobs as jobs

    monkeypatch.setenv("SUMMARY_JOB_MAX_FINISHED_PER_USER", "2")
    monkeypatch.setenv("SUMMARY_JOB_MAX_FINISHED", str(total))
    now = datetime.now(timezone.utc)
    store = {
        str(i): jobs.SummaryJob(
            id=str(i), user_id=owner, status=jobs.COMPLETED,
            finished_at=now - timedelta(seconds=5 - i),
        )
        for i, owner in enumerate(("a", "b", "b", "b", "c"))
    }
    store["active"] = jobs.SummaryJob(id="active", user_id="b", status=jobs.RUNNING)
    monkeypatch.setattr(jobs, "_jobs", store)
    jobs._sweep(now)
    assert set(store) == expected | {"active"}


@pytest.fixture()
def client():
    mock_transcriber = MagicMock()
    with (
        patch("api.GigaAMTranscriber", return_value=mock_transcriber),
        patch("routers.analysis.check_limit"),
        patch("gigaam_transcriber.usage.track_usage"),
    ):
        from api import app
        from gigaam_transcriber.database import Base, engine

        async def _create_tables():
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

        asyncio.run(_create_tables())

        # Key the override by the router-held function object — see the note
        # in tests/test_jobs_api.py about importlib.reload in earlier suites.
        import routers.analysis as ra

        app.dependency_overrides[ra.get_current_user] = lambda: make_mock_user()
        with TestClient(app) as c:
            c.headers.update({"Authorization": "Bearer test"})
            yield c, app, ra
        app.dependency_overrides.clear()
        from gigaam_transcriber import summary_jobs

        summary_jobs.clear_store()


def _llm_configured(api_key="test-key"):
    mock = MagicMock()
    mock.config.api_key = api_key
    mock.config.model = "default-model"
    mock.config.base_url = "http://test"
    return mock


def _fake_compute(markdown="# Итог\n\n- пункт", per_call=0.03, chunks=3, seen=None):
    """Stand-in for summarizer._generate_summary_compute with the same contract."""

    def compute(text, system_prompt, llm_client, model, progress):
        progress("map", 0, chunks)
        for i in range(chunks):
            time.sleep(per_call)
            progress("map", i + 1, chunks)
        progress("reduce", 0, 1)
        time.sleep(per_call)
        progress("reduce", 1, 1)
        if seen is not None:
            seen.append((text, system_prompt, model))
        return markdown

    return compute


def _wait_terminal(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = client.get(f"/api/summary/jobs/{job_id}")
        if last.status_code == 200 and last.json().get("status") in TERMINAL:
            return last.json()
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached a terminal state: {last and last.text}")


def _create(client, text="Some long text", **extra):
    body = {"text": text, "template_key": "general", **extra}
    return client.post("/api/summary/jobs", json=body)


class TestSummaryJobsApi:
    def test_create_returns_202_at_once_and_completes_unpolled(self, client):
        c, _, _ = client
        seen: list = []
        t0 = time.monotonic()
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute(seen=seen)
        ):
            resp = _create(c, text="Речь длинного диалога " * 50, model="custom-model")
            assert time.monotonic() - t0 < 1.0, "creation must not wait for the LLM chain"
            assert resp.status_code == 202, resp.text
            job = resp.json()
            assert job["status"] in ("queued", "running")
            assert job["result"] is None and job["error"] is None

            final = _wait_terminal(c, job["id"])
        assert final["status"] == "completed"
        assert final["progress"] == 1.0
        assert final["result"] == {"summary_markdown": "# Итог\n\n- пункт"}
        assert final["chunks_done"] == final["chunks_total"] == 3
        assert final["started_at"] and final["finished_at"]
        # the job got the request's text, the resolved template and the model
        assert seen[0][0].startswith("Речь длинного диалога")
        assert seen[0][1] and "шаблон" not in seen[0][1].lower()
        assert seen[0][2] == "custom-model"

    def test_nothing_is_saved_into_transcriptions(self, client):
        c, _, _ = client
        before = c.get("/api/saved-transcriptions").json()
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute()
        ):
            job = _create(c).json()
            _wait_terminal(c, job["id"])
        after = c.get("/api/saved-transcriptions").json()
        items_before = before["items"] if isinstance(before, dict) else before
        items_after = after["items"] if isinstance(after, dict) else after
        assert items_after == items_before, "the summary job must not write into saved transcriptions"

    def test_progress_is_visible_while_running(self, client):
        c, _, _ = client
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute(per_call=0.25, chunks=4)
        ):
            job = _create(c).json()
            seen_running = None
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                cur = c.get(f"/api/summary/jobs/{job['id']}").json()
                if cur["status"] == "running" and cur["chunks_done"] >= 1:
                    seen_running = cur
                    break
                time.sleep(0.02)
            assert seen_running is not None, "never observed the running state"
            assert seen_running["stage"] == "map"
            assert seen_running["chunks_total"] == 4
            assert 0 < seen_running["progress"] < 1
            final = _wait_terminal(c, job["id"])
        assert final["status"] == "completed"

    def test_unknown_template_is_rejected_before_a_job_exists(self, client):
        c, _, _ = client
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary"
        ) as compute:
            resp = _create(c, template_key="nope")
        assert resp.status_code == 400
        assert "nope" in resp.json()["detail"]
        compute.assert_not_called()

    def test_llm_not_configured(self, client):
        c, _, _ = client
        with patch("routers.analysis.llm_client", _llm_configured(api_key="")):
            resp = _create(c)
        assert resp.status_code == 503

    @pytest.mark.parametrize(
        "exc, code",
        [
            (RuntimeError("boom"), "internal_error"),
            (ConnectionError("down"), "upstream_unavailable"),
            (ValueError("Текст слишком длинный"), "invalid_request"),
            (
                SummaryIncompleteError(
                    "LLM returned an empty or incomplete summary (finish_reason=length, max_tokens=8192)"
                ),
                "upstream_incomplete",
            ),
            (SummaryContextError("Model context limit exceeded"), "upstream_context_exceeded"),
        ],
    )
    def test_compute_failure_is_reported_on_the_job(self, client, exc, code):
        c, _, _ = client

        def compute(text, system_prompt, llm_client, model, progress):
            progress("map", 0, 1)
            raise exc

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", compute
        ):
            job = _create(c).json()
            final = _wait_terminal(c, job["id"])
        assert final["status"] == "failed"
        assert final["stage"] == "error"
        assert final["error"]["code"] == code
        assert final["result"] is None
        if code == "internal_error":
            assert final["error"]["message"] == "Internal server error"

    def test_cancel_stops_the_chain_between_calls(self, client):
        c, _, _ = client
        steps: list[int] = []

        def compute(text, system_prompt, llm_client, model, progress):
            for i in range(60):
                steps.append(i)
                time.sleep(0.03)
                progress("map", i + 1, 60)
            return "should not get here"

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", compute
        ):
            job = _create(c).json()
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not steps:
                time.sleep(0.01)
            resp = c.delete(f"/api/summary/jobs/{job['id']}")
            assert resp.status_code == 200
            assert resp.json()["status"] in ("running", "cancelled")
            final = _wait_terminal(c, job["id"])
        assert final["status"] == "cancelled"
        assert final["result"] is None
        assert len(steps) < 60, "the chain kept calling the LLM after cancel"

    def test_cancel_job_that_is_still_queued(self, client, monkeypatch):
        c, _, _ = client
        monkeypatch.setenv("MAX_CONCURRENT_SUMMARY_JOBS", "1")
        release = threading.Event()
        started = threading.Event()

        def blocker(text, system_prompt, llm_client, model, progress):
            started.set()
            release.wait(5)
            progress("map", 1, 1)
            return "first"

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", blocker
        ):
            first = _create(c).json()
            assert started.wait(3)
            second = _create(c).json()
            assert second["status"] == "queued"
            resp = c.delete(f"/api/summary/jobs/{second['id']}")
            assert resp.status_code == 200
            assert resp.json()["status"] == "cancelled"
            release.set()
            assert _wait_terminal(c, first["id"])["status"] == "completed"
            assert c.get(f"/api/summary/jobs/{second['id']}").json()["status"] == "cancelled"

    def test_cancel_during_the_final_call_keeps_the_result(self, client):
        """The hook runs before each call and never after the last one: a
        cancel that lands while the final call is in flight does not discard
        the finished result."""
        c, _, _ = client
        last_call = threading.Event()

        def compute(text, system_prompt, llm_client, model, progress):
            for i in range(3):
                progress("map", i, 3)
                if i == 2:
                    last_call.set()
                time.sleep(0.15)
            return "# Итог последнего вызова"

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", compute
        ):
            job = _create(c).json()
            assert last_call.wait(3)
            resp = c.delete(f"/api/summary/jobs/{job['id']}")
            assert resp.status_code == 200
            assert resp.json()["status"] == "running"
            assert resp.json()["cancel_requested"] is True
            final = _wait_terminal(c, job["id"])
        assert final["status"] == "completed"
        assert final["result"]["summary_markdown"] == "# Итог последнего вызова"

    def test_active_jobs_per_user_are_capped(self, client, monkeypatch):
        c, _, _ = client
        monkeypatch.setenv("MAX_ACTIVE_SUMMARY_JOBS_PER_USER", "2")
        release = threading.Event()
        started = threading.Barrier(3)  # both workers + the test thread

        def compute(text, system_prompt, llm_client, model, progress):
            started.wait(3)
            release.wait(5)
            progress("map", 0, 1)
            return f"summary of {text}"

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", compute
        ):
            first = _create(c, text="one").json()
            second = _create(c, text="two").json()
            assert started.wait(3), "both jobs did not start"
            assert _create(c, text="three").status_code == 429
            release.set()
            assert _wait_terminal(c, first["id"])["status"] == "completed"
            assert _wait_terminal(c, second["id"])["status"] == "completed"
        # Finished jobs do not count: the user can start again.
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", compute
        ):
            release.set()
            third = _create(c, text="three").json()
        assert third["status"] in ("queued", "running", "completed")

    def test_empty_text_is_rejected(self, client):
        c, _, _ = client
        with patch("routers.analysis.llm_client", _llm_configured()):
            assert _create(c, text="   \n").status_code == 400

    def test_task_cancelled_while_queued_marks_the_job_cancelled(self, client, monkeypatch):
        """Loop shutdown cancels the asyncio task of a job still waiting for
        its slot; the job must not stay ``queued`` forever."""
        c, _, _ = client
        monkeypatch.setenv("MAX_CONCURRENT_SUMMARY_JOBS", "1")
        release = threading.Event()
        started = threading.Event()

        def blocker(text, system_prompt, llm_client, model, progress):
            if text == "first":
                started.set()
                release.wait(5)
            progress("map", 0, 1)
            return f"summary of {text}"

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", blocker
        ):
            first = _create(c, text="first").json()
            assert started.wait(3)
            second = _create(c, text="second").json()
            assert second["status"] == "queued"
            from gigaam_transcriber import summary_jobs

            task = next(
                t for t in summary_jobs._tasks if t.get_name() == f"summary-job-{second['id']}"
            )
            task.get_loop().call_soon_threadsafe(task.cancel)
            release.set()
            final = _wait_terminal(c, second["id"])
            assert _wait_terminal(c, first["id"])["status"] == "completed"
        assert final["status"] == "cancelled"
        assert final["finished_at"] is not None
        assert final["result"] is None

    def test_busy_server_queues_the_second_job(self, client, monkeypatch):
        c, _, _ = client
        monkeypatch.setenv("MAX_CONCURRENT_SUMMARY_JOBS", "1")
        release = threading.Event()
        started = threading.Event()
        order: list[str] = []

        def compute(text, system_prompt, llm_client, model, progress):
            if text == "first":
                started.set()
                release.wait(5)
            order.append(text)
            progress("map", 1, 1)
            return f"summary of {text}"

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", compute
        ):
            first = _create(c, text="first").json()
            assert started.wait(3)
            second = _create(c, text="second").json()
            assert second["status"] == "queued"
            time.sleep(0.1)
            assert c.get(f"/api/summary/jobs/{second['id']}").json()["status"] == "queued"
            release.set()
            f1 = _wait_terminal(c, first["id"])
            f2 = _wait_terminal(c, second["id"])
        assert f1["status"] == f2["status"] == "completed"
        assert order == ["first", "second"]

    def test_users_only_see_their_own_jobs(self, client):
        c, app, ra = client
        from gigaam_transcriber.models import User

        def other():
            return User(
                id="other-user",
                email="o@o.com",
                username="other",
                password_hash="",
                role="user",
                is_active=True,
            )

        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute()
        ):
            job = _create(c).json()
            app.dependency_overrides[ra.get_current_user] = other
            try:
                assert c.get(f"/api/summary/jobs/{job['id']}").status_code == 404
                assert c.delete(f"/api/summary/jobs/{job['id']}").status_code == 404
            finally:
                app.dependency_overrides[ra.get_current_user] = lambda: make_mock_user()
            assert _wait_terminal(c, job["id"])["status"] == "completed"

    def test_unauthenticated(self, client):
        c, app, ra = client
        app.dependency_overrides.pop(ra.get_current_user, None)
        try:
            resp = c.post("/api/summary/jobs", json={"text": "x"})
            assert resp.status_code in (401, 403)
            assert c.get("/api/summary/jobs/nope").status_code in (401, 403)
        finally:
            app.dependency_overrides[ra.get_current_user] = lambda: make_mock_user()

    def test_unknown_job_id_is_404(self, client):
        c, _, _ = client
        assert c.get("/api/summary/jobs/nope").status_code == 404

    def test_finished_jobs_expire_by_ttl(self, client, monkeypatch):
        c, _, _ = client
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute()
        ):
            job = _create(c).json()
            _wait_terminal(c, job["id"])
            assert c.get(f"/api/summary/jobs/{job['id']}").status_code == 200
            monkeypatch.setenv("SUMMARY_JOB_TTL_S", "0")
            assert c.get(f"/api/summary/jobs/{job['id']}").status_code == 404

    def test_finished_jobs_are_capped_per_user(self, client, monkeypatch):
        c, _, _ = client
        monkeypatch.setenv("SUMMARY_JOB_MAX_FINISHED_PER_USER", "1")
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute()
        ):
            first = _create(c).json()
            _wait_terminal(c, first["id"])
            second = _create(c).json()
            _wait_terminal(c, second["id"])
        assert c.get(f"/api/summary/jobs/{first['id']}").status_code == 404
        assert c.get(f"/api/summary/jobs/{second['id']}").status_code == 200

    def test_usage_is_counted_once_per_finished_job(self, client):
        c, _, _ = client
        with patch("routers.analysis.llm_client", _llm_configured()), patch(
            "routers.analysis.compute_summary", _fake_compute()
        ), patch("gigaam_transcriber.usage.track_usage", new=MagicMock()) as track:
            job = _create(c).json()
            _wait_terminal(c, job["id"])
            # usage tracking runs after the terminal state is published
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not track.called:
                time.sleep(0.02)
        assert track.call_count == 1
        assert track.call_args.args[1:] == ("test-user-id", "llm_call", 1.0)


class TestComputeProgressPlumbing:
    """The real compute reports every LLM call so the job can show progress."""

    def _client(self):
        from gigaam_transcriber.summarizer import LLMClient, LLMClientConfig

        client = LLMClient(LLMClientConfig(api_key="k", base_url="http://test", model="m"))
        client.call = MagicMock(  # type: ignore[method-assign]
            side_effect=lambda system_prompt, user_text, max_tokens=4096, model_override=None, require_complete=False: "часть"
        )
        return client

    def test_multi_chunk_sequence(self):
        from gigaam_transcriber.summarizer import _generate_summary_compute

        llm = self._client()
        seen: list[tuple[str, int, int]] = []
        text = ("Слово за слово, реплика за репликой. " * 700).strip()  # ~5 chunks
        out = _generate_summary_compute(text, "промпт", llm, None, lambda *a: seen.append(a))
        assert out == "часть"
        chunks = llm.call.call_count - 1  # map calls + one simple reduce
        assert chunks >= 2
        assert seen == [("map", i, chunks) for i in range(chunks)] + [
            ("reduce", 0, 1),
            ("reduce", 1, 1),
        ]

    def test_single_chunk_sequence(self):
        from gigaam_transcriber.summarizer import _generate_summary_compute

        llm = self._client()
        seen: list[tuple[str, int, int]] = []
        _generate_summary_compute("Короткий текст.", "промпт", llm, None, lambda *a: seen.append(a))
        assert llm.call.call_count == 1
        # The hook runs before each call only: nothing after the last one.
        assert seen == [("map", 0, 1)]

    def test_raising_in_progress_hook_aborts_before_the_next_call(self):
        from gigaam_transcriber.summarizer import _generate_summary_compute

        llm = self._client()

        def hook(stage, done, total):
            if done >= 1:
                raise RuntimeError("stop")

        text = ("Слово за слово, реплика за репликой. " * 700).strip()
        with pytest.raises(RuntimeError):
            _generate_summary_compute(text, "промпт", llm, None, hook)
        assert llm.call.call_count == 1  # nothing after the abort

    def test_without_hook_behaves_as_before(self):
        from gigaam_transcriber.summarizer import _generate_summary_compute

        llm = self._client()
        out = _generate_summary_compute("Короткий текст.", "промпт", llm, None)
        assert out == "часть" and llm.call.call_count == 1
