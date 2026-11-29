import asyncio
import json
import re
import threading
import time
from collections import defaultdict
from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from gigaam_transcriber.live_hints_models import SourceWord
from gigaam_transcriber.live_stream_client import FlushResult, SidecarError, SidecarStream, reap
from gigaam_transcriber.live_stream_session import LiveStreamSession
from tests.test_live_hints_ws import USER_ID, auth_frame, expect_close, make_app

PCM = b"\x12\x34" * 1600
CONFIG = {"type": "session_config", "template_key": "negotiation"}
OPT_IN = {**CONFIG, "audio_protocol": "pcm_stream_v2"}
PATH = "/api/live-hints/ws"


class FakeSidecar:
    def __init__(self):
        self.ready = True
        self.fail = None
        self.realistic = False  # report end = samples so far / 16000 instead of a huge constant
        self.refuse_at = None  # stream number answered with {"type": "refused"} + close 4429
        self.idle_at = {}  # stream number -> idle seconds before {"type": "error", "code": "idle"} + 4413
        self.drop_at = {}  # stream number -> idle seconds before an abrupt close(1011), no error frame
        self.fault_at = {}  # stream number -> idle seconds before {"type": "error", "code": "provider_error"} + 4413
        self.packets = defaultdict(list)
        self.pings = defaultdict(int)  # keepalive frames per stream; never audio, never a flush
        self.connections = 0
        self.released = []  # streams that reached "ready" and were then closed by the client
        self.opened = threading.Event()
        self.taken_down = threading.Event()

    def request(self, connection, request):
        if request.path == "/healthz":
            body = json.dumps({"ready": self.ready})
            return connection.respond(HTTPStatus.OK if self.ready else HTTPStatus.SERVICE_UNAVAILABLE, body)
        assert request.path == "/internal/v1/stream"

    def take_down(self):
        """Stop listening: later connects are refused at the TCP level."""
        if not self.taken_down.is_set():
            self.loop.call_soon_threadsafe(self.stop.set)

    async def stream(self, ws):
        self.connections += 1
        stream_id = self.connections
        n = samples = 0

        async def send(**frame):
            await ws.send(json.dumps(frame))

        async def delta(text):
            nonlocal n
            end = samples / 16000 if self.realistic else 9
            await send(type="delta", words=[{"n": n, "text": text, "start": 0, "end": end}])
            n += 1

        try:
            if self.refuse_at == stream_id:
                await send(type="refused", reason="capacity")
                await ws.close(4429)
                return
            await send(type="ready", stream_id=stream_id)
            self.opened.set()
            try:
                while True:
                    idle = self.idle_at.get(stream_id)
                    fault = self.drop_at.get(stream_id) or self.fault_at.get(stream_id)
                    try:
                        packet = await asyncio.wait_for(ws.recv(), idle or fault)  # any frame resets the lease
                    except asyncio.TimeoutError:
                        if idle:
                            await send(type="error", code="idle")
                            await ws.close(4413)
                        elif self.drop_at.get(stream_id):
                            await ws.close(1011)
                        else:
                            await send(type="error", code="provider_error")
                            await ws.close(4413)
                        return
                    if isinstance(packet, bytes):
                        self.packets[stream_id].append(packet)
                        samples += len(packet) // 2
                        if self.fail == "disconnect":
                            await ws.close(1011)
                            return
                        if self.fail == "error":
                            await send(type="error", code="inference_timeout")
                            await ws.close(4413)
                            return
                        await delta("repeat")
                    else:
                        frame = json.loads(packet)
                        if frame == {"type": "ping"}:
                            self.pings[stream_id] += 1
                            continue
                        assert frame == {"type": "flush"}
                        if samples:
                            await delta("tail")
                        await send(type="done", samples=samples, words=n)
                        await ws.close(1000)
                        return
            finally:
                self.released.append(stream_id)
        except ConnectionClosed:
            pass


@pytest.fixture
def sidecar(monkeypatch):
    fake = FakeSidecar()
    online = threading.Event()

    async def run():
        async with serve(fake.stream, "127.0.0.1", 0, process_request=fake.request) as server:
            fake.endpoint = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            fake.loop = asyncio.get_running_loop()
            fake.stop = asyncio.Event()
            online.set()
            await fake.stop.wait()
            fake.taken_down.set()

    thread = threading.Thread(target=asyncio.run, args=(run(),), daemon=True)
    thread.start()
    assert online.wait(3)
    monkeypatch.setenv("LIVE_ASR_MODE", "stream")
    monkeypatch.setenv("LIVE_ASR_ENDPOINT", fake.endpoint)
    monkeypatch.delenv("LIVE_ASR_CANARY_USER_ID", raising=False)
    yield fake
    fake.take_down()
    thread.join(3)
    assert not thread.is_alive()


def authenticate(ws):
    ws.send_text(auth_frame())
    assert ws.receive_json() == {"type": "auth_ok", "protocol": 1, "seq": 1}


def start(ws, **config):
    ws.send_json({**OPT_IN, **config})
    ack = ws.receive_json()
    assert ack.get("audio_protocols") == ["pcm_stream_v2"]
    assert ack["status"] == "ready"
    assert ack["protocol"] == 2
    assert ack["audio_protocol"] == "pcm_stream_v2"
    assert ack["packet_ms"] == 100
    assert ack["max_packet_samples"] == 1600


def audio(ws, source, seq, pcm=PCM):
    ws.send_bytes(bytes([source]) + seq.to_bytes(4, "little") + pcm)


def until(ws, kind):
    events = []
    while True:
        event = ws.receive_json()
        assert event["type"] != "error", event
        events.append(event)
        if event["type"] == kind:
            return events


def receive_json_within(ws, seconds):
    """``ws.receive_json()`` with an upper bound: a frame that never comes fails instead of hanging."""
    box = []
    thread = threading.Thread(target=lambda: box.append(ws.receive_json()), daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"no frame within {seconds}s"
    return box[0]


def test_v2_interleaved_pause_resume_preserves_bytes_words_and_clocks(sidecar, monkeypatch):
    app = make_app(monkeypatch)
    other_pcm = b"\x56\x78" * 800
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)
        audio(ws, 1, 0)
        audio(ws, 2, 0, other_pcm)
        audio(ws, 1, 1)
        ws.send_json({"type": "pause"})
        paused = until(ws, "paused")
        final = {item["source"]: item for item in paused if item["type"] == "transcript"}
        assert {source: (item["text"], item["covered_word_n"]) for source, item in final.items()} == {
            1: ("repeat repeat tail", 2), 2: ("repeat tail", 1),
        }
        assert final[1]["end"] == pytest.approx(0.2)
        assert final[2]["end"] == pytest.approx(0.05)
        ws.send_json({"type": "resume"})
        until(ws, "resumed")
        audio(ws, 1, 0)
        ws.send_json({"type": "stop"})
        stopped = until(ws, "stopped")
        preview = [item for item in stopped if item["type"] == "preview"]
        assert [word["n"] for item in preview for word in item["words"]] == [3, 4]
        assert preview[0]["epoch"] > next(item["epoch"] for item in paused if item["type"] == "preview")
        assert preview[0]["words"][0]["end"] == pytest.approx(0.3)
        assert [item["text"] for item in stopped if item["type"] == "transcript"] == ["repeat tail"]
        ws.send_json({"type": "stop"})
        ws.send_json({"type": "hint_feedback", "hint_id": "missing", "rating": "like"})
        assert ws.receive_json()["type"] == "feedback_ack"
    assert sorted(sidecar.packets.values()) == sorted([[PCM, PCM], [other_pcm], [PCM]])
    app.state.adapter.process_chunk_bytes.assert_not_awaited()


def test_v2_word_times_are_session_relative_across_resume(sidecar, monkeypatch):
    sidecar.realistic = True
    app = make_app(monkeypatch)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)
        audio(ws, 1, 0)
        audio(ws, 1, 1)
        ws.send_json({"type": "pause"})
        paused = until(ws, "paused")
        epoch_before = next(item["epoch"] for item in paused if item["type"] == "preview")
        assert {item["text"]: item["covered_word_n"] for item in paused if item["type"] == "transcript"} == {
            "repeat repeat tail": 2,
        }
        ws.send_json({"type": "resume"})
        until(ws, "resumed")
        audio(ws, 1, 0)
        ws.send_json({"type": "stop"})
        stopped = until(ws, "stopped")
        preview = [item for item in stopped if item["type"] == "preview"]
        assert len(preview) == 2  # one delta frame per word: post-resume word + flush tail
        assert {item["epoch"] for item in preview} == {epoch_before + 1}
        words = [word for item in preview for word in item["words"]]
        assert [word["n"] for word in words] == [3, 4]
        for word in words:
            assert word["start"] == pytest.approx(0.2)
            assert word["end"] == pytest.approx(0.3)
        final = [item for item in stopped if item["type"] == "transcript"]
        assert len(final) == 1
        assert final[0]["text"] == "repeat tail"
        assert final[0]["covered_word_n"] == 4
        assert final[0]["start"] == pytest.approx(0.2)
        assert final[0]["end"] == pytest.approx(0.3)


@pytest.mark.parametrize("offline_after_advertisement", [False, True])
def test_advertisement_is_eligibility_not_readiness(sidecar, monkeypatch, offline_after_advertisement):
    sidecar.ready = offline_after_advertisement
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        ws.send_json(CONFIG)
        assert ws.receive_json().get("audio_protocols") == ["pcm_stream_v2"]
        sidecar.ready = False
        ws.send_json(OPT_IN)
        assert ws.receive_json()["code"] == "stream_unavailable"
        expect_close(ws, 4420)


@pytest.mark.parametrize("canary,advertised", [(USER_ID, True), ("someone-else", False)])
def test_canary_eligibility_does_not_change_legacy_audio(sidecar, monkeypatch, canary, advertised):
    monkeypatch.setenv("LIVE_ASR_CANARY_USER_ID", canary)
    app = make_app(monkeypatch)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        ws.send_json(CONFIG)
        assert ("pcm_stream_v2" in ws.receive_json().get("audio_protocols", [])) is advertised
        ws.send_bytes(b"\x01legacy")
        assert until(ws, "transcript")[-1]["text"] == "привет мир"
    app.state.adapter.process_chunk_bytes.assert_awaited_once_with(b"legacy", "mic")
    assert sidecar.connections == 0


@pytest.mark.parametrize("source,seq,pcm", [(1, 1, PCM), (1, 0, PCM + b"00"), (1, 0, b"x"),
                                            (0, 0, PCM), (2, 0, PCM), (1, 0, b"")])
def test_bad_or_unconfigured_packet_is_incomplete(sidecar, monkeypatch, source, seq, pcm):
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, source, seq, pcm)
        error = ws.receive_json()
        assert error["code"] == "audio_gap" and error["incomplete"] is True
        expect_close(ws, 4413)
    assert not sidecar.packets


@pytest.mark.parametrize("failure", ["error", "disconnect"])
def test_provider_failure_does_not_switch_to_v1(sidecar, monkeypatch, failure):
    sidecar.fail = failure
    app = make_app(monkeypatch)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, 1, 0)
        error = ws.receive_json()
        assert error["code"] == "provider_error" and error["incomplete"] is True
        expect_close(ws, 4413)
    app.state.adapter.process_chunk_bytes.assert_not_awaited()


def test_reject_audio_after_pause_barrier(sidecar, monkeypatch):
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        ws.send_json({"type": "pause"})
        until(ws, "paused")
        audio(ws, 1, 0)
        assert ws.receive_json()["code"] == "audio_gap"
        expect_close(ws, 4413)
    assert not sidecar.packets


def test_preview_does_not_feed_manual_hints_before_commit(sidecar, monkeypatch):
    app = make_app(monkeypatch)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False, sources=[1])
        audio(ws, 1, 0)
        assert until(ws, "preview")[-1]["words"][0]["text"] == "repeat"
        ws.send_json({"type": "hint_request"})
        ws.send_json({"type": "hint_feedback", "hint_id": "missing", "rating": "like"})
        assert ws.receive_json()["type"] == "feedback_ack"
        app.state.cascade.run.assert_not_called()
        # The existing save path consumes transcript events, never previews.
        committed = until(ws, "transcript")[-1]
        assert committed["text"] == "repeat"
        assert committed["covered_word_n"] == 0


def test_overflow_fails_without_dropping_or_replaying(sidecar, monkeypatch):
    async def blocked_send(self, pcm):
        await asyncio.Event().wait()

    monkeypatch.setattr(SidecarStream, "send_pcm", blocked_send)
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        for seq in range(12):
            audio(ws, 1, seq)
        error = ws.receive_json()
        assert error["code"] == "overflow" and error["incomplete"] is True
        expect_close(ws, 4413)
    assert not sidecar.packets


# ── final-wave review regressions ────────────────────────────────────────────


def test_start_rollback_releases_lease_when_second_stream_is_refused(sidecar, monkeypatch):
    sidecar.refuse_at = 2
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        ws.send_json(OPT_IN)
        began = time.monotonic()
        assert ws.receive_json()["code"] == "stream_unavailable"
        expect_close(ws, 4420)
        assert time.monotonic() - began < 2
    deadline = time.monotonic() + 1
    while not sidecar.released and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sidecar.released == [1]  # the lease opened before the refusal was handed back


def test_idle_unused_socket_is_reopened_lazily(sidecar, monkeypatch):
    sidecar.idle_at = {2: 0.05}  # the reserved tab socket is never fed and idles out
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)
        audio(ws, 1, 0)
        assert until(ws, "preview")[-1]["source"] == 1
        time.sleep(0.2)
        ws.send_json({"type": "hint_feedback", "hint_id": "missing", "rating": "like"})
        assert ws.receive_json()["type"] == "feedback_ack"  # no failure was queued before the marker
        audio(ws, 1, 1)
        assert until(ws, "preview")[-1]["source"] == 1  # mic keeps streaming
        assert sidecar.released == [2]
        audio(ws, 2, 0)
        assert until(ws, "preview")[-1]["source"] == 2  # tab reached a reopened stream
        assert sidecar.packets[3] == [PCM]
        ws.send_json({"type": "stop"})
        stopped = until(ws, "stopped")
        final = {item["source"]: item["text"] for item in stopped if item["type"] == "transcript"}
        assert final == {1: "repeat repeat tail", 2: "repeat tail"}


def test_resume_with_sidecar_down_is_incomplete(sidecar, monkeypatch):
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, 1, 0)
        ws.send_json({"type": "pause"})
        until(ws, "paused")
        sidecar.take_down()
        assert sidecar.taken_down.wait(3)
        ws.send_json({"type": "resume"})
        error = ws.receive_json()
        assert error["type"] == "error" and error["code"] == "provider_error"
        assert error["incomplete"] is True and "resume barrier failed" in error["message"]
        expect_close(ws, 4413)


def test_opt_in_after_legacy_audio_is_refused(sidecar, monkeypatch):
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        ws.send_json(CONFIG)
        ws.receive_json()
        ws.send_bytes(b"\x01legacy")
        assert until(ws, "transcript")[-1]["text"] == "привет мир"
        ws.send_json(OPT_IN)
        assert ws.receive_json()["code"] == "stream_unavailable"
        expect_close(ws, 4420)
    assert sidecar.connections == 0


def test_reserved_sockets_open_for_both_tags(sidecar, monkeypatch):
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        assert sidecar.connections == 2
        audio(ws, 2, 0)
        error = ws.receive_json()
        assert error["code"] == "audio_gap" and error["incomplete"] is True
        expect_close(ws, 4413)
    assert not sidecar.packets


def test_oversized_v2_frame_is_incomplete(sidecar, monkeypatch):
    monkeypatch.setenv("WS_MAX_FRAME_BYTES", "4096")  # below the default 1 MiB frame cap
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, 1, 0, b"\0" * 5000)
        error = ws.receive_json()
        assert error["code"] == "audio_gap" and error["incomplete"] is True
        expect_close(ws, 4413)
    assert not sidecar.packets


def test_stop_is_terminal(sidecar, monkeypatch):
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, 1, 0)
        ws.send_json({"type": "stop"})
        until(ws, "stopped")
        ws.send_json({"type": "pause"})
        ws.send_json({"type": "resume"})
        ws.send_json({"type": "hint_feedback", "hint_id": "missing", "rating": "like"})
        assert ws.receive_json()["type"] == "feedback_ack"  # no paused/resumed ack before the marker
        audio(ws, 1, 0)
        assert ws.receive_json()["code"] == "audio_gap"
        expect_close(ws, 4413)


def test_provider_error_keeps_sidecar_code(sidecar, monkeypatch):
    sidecar.fail = "error"
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, 1, 0)
        error = ws.receive_json()
        assert error["code"] == "provider_error" and error["incomplete"] is True
        assert "inference_timeout" in error["message"]
        expect_close(ws, 4413)


def _bare_session(endpoint, failures=None, acks=None, **kwargs):
    async def send(message):
        if acks is not None:
            acks.append(message)

    async def failure(code, message):
        if failures is not None:
            failures.append((code, message))

    return LiveStreamSession(
        endpoint,
        [1, 2],
        emit=lambda message: None,
        send=send,
        on_commit=lambda *args: None,
        on_failure=failure,
        **kwargs,
    )


async def wait_until(predicate, seconds=2.0):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    assert predicate()


@pytest.mark.asyncio
async def test_barrier_flush_waits_for_sibling_before_failing(sidecar):
    session = _bare_session(sidecar.endpoint)
    await session.start()
    order = []
    release = asyncio.Event()
    asyncio.get_running_loop().call_later(0.05, release.set)

    async def failing():
        order.append("1 failed")
        raise SidecarError("closed", "boom")

    async def slow():
        await release.wait()
        order.append("2 flushed")
        return FlushResult(0, 0)

    session._sources[1].stream.flush = failing
    session._sources[2].stream.flush = slow
    with pytest.raises(SidecarError):
        await session._drain_and_flush()
    assert order == ["1 failed", "2 flushed"]
    await session.aclose()


@pytest.mark.asyncio
async def test_aclose_cancels_every_chained_barrier(sidecar):
    gate = asyncio.Event()

    async def blocking_commit(*args):
        await gate.wait()

    session = _bare_session(sidecar.endpoint)
    session._on_commit = blocking_commit
    await session.start()
    session._sources[1].pending.append(SourceWord(n=0, text="word", start=0.0, end=0.1))
    session.submit("pause")  # parks in commit_pending(), which no socket close can un-park
    await asyncio.sleep(0.01)
    session.submit("stop")  # chained behind the parked pause, not yet started when teardown begins
    barriers = {t for t in asyncio.all_tasks() if t.get_name() in ("lh-stream-pause", "lh-stream-stop")}
    assert len(barriers) == 2
    await session.aclose()
    assert all(task.done() for task in barriers)


# ── round-2 review regressions ───────────────────────────────────────────────


@pytest.mark.parametrize("loss", ["drop", "fault"])
def test_sidecar_loss_before_first_audio_is_incomplete(sidecar, monkeypatch, loss):
    clock = {1: 0.05, 2: 0.05}
    if loss == "drop":
        sidecar.drop_at = clock
    else:
        sidecar.fault_at = clock
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)  # both sockets reserved, no audio yet
        error = receive_json_within(ws, 3)
        assert error["type"] == "error" and error["code"] == "provider_error"
        assert error["incomplete"] is True
        assert re.fullmatch(r"source [12]: sidecar (closed|provider_error): .*", error["message"])
        expect_close(ws, 4413)
    assert not sidecar.packets


def test_v2_cumulative_cap_is_overflow_incomplete(sidecar, monkeypatch):
    monkeypatch.setenv("WS_MAX_TOTAL_BYTES", "8000")  # two 3204-byte frames fit, the third crosses it
    with TestClient(make_app(monkeypatch)) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, sources=[1])
        audio(ws, 1, 0)
        audio(ws, 1, 1)
        deadline = time.monotonic() + 2
        while len(sidecar.packets[1]) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sidecar.packets[1] == [PCM, PCM]
        audio(ws, 1, 2)
        events = []
        while True:
            events.append(receive_json_within(ws, 3))
            if events[-1]["type"] == "error":
                break
        assert all(item["type"] == "preview" for item in events[:-1])
        assert events[-1]["code"] == "overflow" and events[-1]["incomplete"] is True
        expect_close(ws, 4413)
    assert sidecar.packets[1] == [PCM, PCM]  # the crossing frame never reached the sidecar


@pytest.mark.asyncio
async def test_aclose_during_open_creates_nothing_and_frees_both_leases(sidecar):
    session = _bare_session(sidecar.endpoint)
    opening = asyncio.create_task(session.start())
    await asyncio.sleep(0)  # start() is parked inside its first connect
    await session.aclose()
    await opening
    assert session._committer is None and session._keepalive is None
    await wait_until(lambda: sorted(sidecar.released) == [1, 2])


@pytest.mark.asyncio
async def test_reap_never_mistakes_the_child_for_the_host():
    child = asyncio.create_task(asyncio.sleep(10), name="reap-child")
    await asyncio.sleep(0.01)
    host = asyncio.current_task()
    asyncio.get_running_loop().call_soon(lambda: host.cancel())
    pending = await reap(child, cancel=False)
    assert isinstance(pending, asyncio.CancelledError)  # the host's own, handed back for re-raising
    assert not child.done()  # not cancelled as a side effect of the host's cancellation
    await reap(child)
    assert child.cancelled()


@pytest.mark.asyncio
async def test_keepalive_pings_idle_sockets_and_stops_when_closed(sidecar):
    session = _bare_session(sidecar.endpoint, keepalive_interval=0.02)
    await session.start()
    await wait_until(lambda: sidecar.pings[1] >= 3 and sidecar.pings[2] >= 3)
    assert not sidecar.packets and not sidecar.released  # leases held, no audio fed
    await session.aclose()
    await asyncio.sleep(0.05)
    settled = dict(sidecar.pings)
    await asyncio.sleep(0.1)
    assert dict(sidecar.pings) == settled


@pytest.mark.asyncio
async def test_keepalive_leaves_packet_and_word_accounting_untouched(sidecar):
    acks, failures = [], []
    session = _bare_session(sidecar.endpoint, failures=failures, acks=acks, keepalive_interval=0.02)
    await session.start()
    session.accept("mic", (0).to_bytes(4, "little") + PCM)
    # The mic socket goes quiet between packets, so it is pinged like the never-fed tab socket.
    await wait_until(lambda: sidecar.pings[1] >= 1 and sidecar.pings[2] >= 1)
    session.accept("mic", (1).to_bytes(4, "little") + PCM)
    session.submit("pause")  # the barrier compares the sidecar's accounting with ours
    await wait_until(lambda: acks and acks[-1]["type"] == "paused", seconds=3)
    assert failures == [] and len(acks) == 1 and acks[0]["epoch"] == 0
    assert sidecar.packets[1] == [PCM, PCM] and sidecar.packets[2] == []
    await session.aclose()


@pytest.mark.asyncio
async def test_keepalive_never_pings_a_socket_while_a_barrier_runs(sidecar):
    session = _bare_session(sidecar.endpoint, keepalive_interval=0.02)
    await session.start()
    gate = asyncio.Event()
    asyncio.get_running_loop().call_later(0.1, gate.set)

    async def slow_flush():
        await gate.wait()
        return FlushResult(0, 0)

    for source in session._sources.values():
        source.stream.flush = slow_flush  # five keepalive ticks long, not closing yet
    session.submit("pause")
    await wait_until(lambda: session.flow == "paused", seconds=3)
    assert not sidecar.pings  # nothing lands on a socket that is being flushed
    await session.aclose()


@pytest.mark.asyncio
async def test_ping_failure_ends_the_session_as_provider_error(sidecar, monkeypatch):
    async def dead_ping(self):
        raise SidecarError("closed", "sidecar stream closed: boom")

    monkeypatch.setattr(SidecarStream, "ping", dead_ping)
    failures = []
    session = _bare_session(sidecar.endpoint, failures=failures, keepalive_interval=0.02)
    await session.start()
    await wait_until(lambda: failures, seconds=3)
    assert failures == [
        ("provider_error", "source 1: keepalive failed: sidecar closed: sidecar stream closed: boom")
    ]
    assert session.flow == "failed" and sorted(sidecar.released) == [1, 2]
