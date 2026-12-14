"""Regression tests for adaptive summary planning and complete LLM responses."""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIStatusError

from gigaam_transcriber.summarizer import (
    SUMMARY_TEMPLATES,
    LLMClient,
    LLMClientConfig,
    SummaryContextError,
    SummaryIncompleteError,
    _generate_summary_compute,
    _hierarchical_reduce,
)
from gigaam_transcriber.summary_context import (
    SummaryLimits,
    resolve_limits,
    split_bounded,
    token_count,
)


@pytest.fixture(autouse=True)
def configured_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use an explicitly configured local alias, with no network requests.

    Args:
        monkeypatch: Environment patch fixture.
    """
    monkeypatch.setenv(
        "SUMMARY_MODEL_LIMITS",
        json.dumps(
            {
                "timur_model": {
                    "context_tokens": 393216,
                    "input_tokens": 262144,
                    "output_tokens": 131072,
                }
            }
        ),
    )
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "off")
    monkeypatch.setenv("SUMMARY_STRATEGY", "auto")


def make_client() -> LLMClient:
    """Create an isolated mocked LLM client.

    Returns:
        Client with a mocked completion call.
    """
    client = LLMClient(LLMClientConfig(model="timur_model", base_url="http://test", api_key="test"))
    client.call = MagicMock(return_value="Финальный пересказ")
    return client


@pytest.mark.parametrize("hours", [2, 3, 4, 6])
@pytest.mark.parametrize("template", ["dnd-brief", "dnd-detailed"])
def test_long_transcript_passed_intact(hours: int, template: str) -> None:
    """Ensure long input is sent as one request, without content normalization.

    Args:
        hours: Simulated recording duration at approximately 577 chars/minute.
        template: Summary template key.
    """
    client = make_client()
    line = "[00:15:00] Игрок: Мы открыли дверь, нашли карту и вернулись в город.\n"
    text = (line * (hours * 60 * 577 // len(line))) + "[04:00:00] Конец.\n"
    result = _generate_summary_compute(text, SUMMARY_TEMPLATES[template]["system_prompt"], client)
    assert result == "Финальный пересказ"
    client.call.assert_called_once()
    assert client.call.call_args.args[1] == text
    assert client.call.call_args.kwargs["max_tokens"] == 8192
    assert client.call.call_args.kwargs["require_complete"] is True


def test_split_preserves_long_lines() -> None:
    """Preserve every source character and strictly bound oversized lines."""
    source = "Спикер 1: " + "слово " * 4000 + "\nСпикер 2: " + "я" * 10000
    pieces = split_bounded(source, 512, "timur_model")
    assert "".join(pieces) == source
    assert len(pieces) > 2
    assert all(token_count(piece, "timur_model") <= 512 for piece in pieces)


def test_adaptive_map_reduce(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use larger, bounded evidence chunks and final template only at synthesis.

    Args:
        monkeypatch: Environment patch fixture.
    """
    monkeypatch.setenv(
        "SUMMARY_MODEL_LIMITS",
        json.dumps(
            {"timur_model": {"context_tokens": 18000, "input_tokens": 16000, "output_tokens": 4000}}
        ),
    )
    client = make_client()
    text = "Герои нашли сокровище и спасли деревню.\n" * 2500
    _generate_summary_compute(text, "Шаблон.", client)
    calls = client.call.call_args_list
    assert len(calls) > 2
    assert "".join(call.args[1] for call in calls[:-1]) == text
    assert all("перечень фактов" in call.args[0] for call in calls[:-1])
    limits = SummaryLimits(18000, 16000, 4000)
    for call in calls:
        assert token_count(call.args[1], "timur_model") <= limits.text_budget(
            call.args[0], "timur_model", call.kwargs["max_tokens"]
        )


def test_context_rejection_falls_back() -> None:
    """Retry context rejection with smaller ordered chunks, not lost input."""
    client = make_client()
    client.call.side_effect = [
        SummaryContextError("context"),
        "факт 1",
        "факт 2",
        "факт 3",
        "финал",
    ]
    text = "Событие произошло.\n" * 500
    _generate_summary_compute(text, "Шаблон.", client)
    calls = client.call.call_args_list
    assert calls[0].args[1] == text
    assert "".join(call.args[1] for call in calls[1:-1]) == text


def test_truncation_retries_with_more_output() -> None:
    """Do not publish a truncated direct response."""
    client = make_client()
    client.call.side_effect = [SummaryIncompleteError("length"), "Полный результат"]
    assert _generate_summary_compute("Диалог.", "Шаблон.", client) == "Полный результат"
    assert [c.kwargs["max_tokens"] for c in client.call.call_args_list] == [8192, 16384]


def test_gateway_uses_minimum_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the minimum available capabilities across routing deployments.

    Args:
        monkeypatch: Mocking fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "on")
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "{}")
    response = MagicMock()
    response.json.return_value = {
        "data": [
            {
                "model_name": "timur_model",
                "model_info": {"max_input_tokens": 262144, "max_output_tokens": 131072},
            },
            {
                "model_name": "timur_model",
                "model_info": {"max_input_tokens": 64000, "max_output_tokens": 8000},
            },
            {"model_name": "other", "model_info": {}},
        ]
    }
    get = MagicMock(return_value=response)
    monkeypatch.setattr(httpx, "get", get)
    assert resolve_limits("timur_model", "https://litellm.example/v1", "test") == SummaryLimits(
        64000, 64000, 8000
    )
    assert get.call_args.args[0] == "https://litellm.example/model/info"
    assert get.call_args.kwargs["follow_redirects"] is False


def test_gateway_unavailable_retains_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not guess the context limit after an unavailable metadata endpoint.

    Args:
        monkeypatch: Mocking fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "on")
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "{}")
    monkeypatch.setattr(httpx, "get", MagicMock(side_effect=httpx.ConnectError("unavailable")))
    assert resolve_limits("timur_model", "http://test/v1", "test") is None


def test_reduce_does_not_double_count_input() -> None:
    """Use one reduction when evidence fits the actual remaining context."""
    client = make_client()
    summaries = ["Факт. " * 900, "Событие. " * 900]
    limits = SummaryLimits(16000, 16000, 4096)
    combined = "\n\n---\n\n".join(summaries)
    budget = limits.text_budget("Шаблон.", "timur_model", 4096)
    size = token_count(combined, "timur_model")
    assert budget // 2 < size <= budget
    _hierarchical_reduce(summaries, "Шаблон.", client, limits=limits)
    client.call.assert_called_once()


@pytest.mark.parametrize(
    "reason,content", [("length", "обрезано"), ("stop", ""), ("content_filter", "часть")]
)
def test_llm_rejects_incomplete(reason: str, content: str) -> None:
    """Reject invalid outputs in summary mode at the actual API boundary.

    Args:
        reason: Provider finish reason.
        content: Returned assistant content.
    """
    client = LLMClient(LLMClientConfig(api_key="test"))
    client._client = MagicMock()
    response = client._client.chat.completions.create.return_value
    response.choices = [MagicMock(finish_reason=reason)]
    response.choices[0].message.content = content
    with pytest.raises(SummaryIncompleteError):
        client.call("prompt", "source", require_complete=True)


def test_reduce_retry_respects_output_budget() -> None:
    """Retry a truncated final synthesis with the larger allowed budget."""
    client = make_client()
    client.call.side_effect = [SummaryIncompleteError("length"), "Полный итог"]
    result = _hierarchical_reduce(
        ["Событие 1", "Событие 2"],
        "Шаблон.",
        client,
        limits=SummaryLimits(65536, 65536, 16384),
        output_tokens=8192,
        retry_output_tokens=16384,
    )
    assert result == "Полный итог"
    assert [c.kwargs["max_tokens"] for c in client.call.call_args_list] == [8192, 16384]


def test_cancel_before_retry() -> None:
    """Do not send another request after the progress hook cancels the job."""
    client = make_client()
    client.call.side_effect = [SummaryIncompleteError("length"), "Полный итог"]
    progress = MagicMock(side_effect=[None, RuntimeError("cancelled")])
    with pytest.raises(RuntimeError, match="cancelled"):
        _generate_summary_compute("Диалог.", "Шаблон.", client, progress=progress)
    client.call.assert_called_once()


def test_content_filter_not_retried() -> None:
    """Do not increase the output budget to retry a filtered response."""
    client = make_client()
    client.call.side_effect = SummaryIncompleteError("filtered", retryable=False)
    with pytest.raises(SummaryIncompleteError):
        _generate_summary_compute("Диалог.", "Шаблон.", client)
    client.call.assert_called_once()


def test_uneven_reduce_groups_fit() -> None:
    """Pack every reduce group by its own size rather than the first group."""
    client = make_client()
    limits = SummaryLimits(12000, 12000, 4096)
    summaries = ["начало. " * 100, "середина. " * 4500, "конец. " * 500]
    _hierarchical_reduce(summaries, "Шаблон.", client, limits=limits)
    assert client.call.call_count > 1
    for call in client.call.call_args_list:
        assert token_count(call.args[1], "timur_model") <= limits.text_budget(
            call.args[0], "timur_model", 4096
        )


def test_legacy_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain an explicit compatibility mode despite configured capabilities.

    Args:
        monkeypatch: Environment patch fixture.
    """
    monkeypatch.setenv("SUMMARY_STRATEGY", "legacy")
    client = make_client()
    _generate_summary_compute("Герои нашли карту. " * 1500, "Шаблон.", client)
    assert client.call.call_count > 1


def test_literal_special_tokens_are_counted() -> None:
    """Treat text resembling tokenizer special tokens as ordinary transcript."""
    text = "Реплика: <|endoftext|> <|fim_prefix|>"
    assert token_count(text, "timur_model") > 0
    assert "".join(split_bounded(text, 12, "timur_model")) == text


# ---------------------------------------------------------------------------
# Legacy path: truncated output gets the same single budget retry as adaptive
# ---------------------------------------------------------------------------

LEGACY_TEXT = "Герои нашли карту. " * 1500  # several 3000-token legacy chunks
LEGACY_OUTPUT = 4096
LEGACY_RETRY_OUTPUT = 8192


def _legacy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the legacy path: no configured limits, no metadata lookups.

    Args:
        monkeypatch: Environment patch fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "{}")
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "off")
    monkeypatch.setenv("SUMMARY_STRATEGY", "auto")


def _budgets(client: LLMClient) -> list:
    """Return the max_tokens of every mocked call in order.

    Args:
        client: Mocked client.

    Returns:
        Requested completion budgets.
    """
    return [c.kwargs.get("max_tokens") for c in client.call.call_args_list]


def test_legacy_map_retries_truncated_call_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated legacy chunk summary is retried once with a larger budget.

    Args:
        monkeypatch: Environment patch fixture.
    """
    _legacy_env(monkeypatch)
    client = make_client()
    calls = 0

    def call(prompt: str, source: str, **kwargs) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise SummaryIncompleteError(
                "LLM returned an empty or incomplete summary (finish_reason=length, max_tokens=4096)"
            )
        return "Часть саммари."

    client.call.side_effect = call
    assert _generate_summary_compute(LEGACY_TEXT, "Шаблон.", client) == "Часть саммари."
    budgets = _budgets(client)
    assert budgets[:2] == [LEGACY_OUTPUT, LEGACY_RETRY_OUTPUT]
    assert LEGACY_RETRY_OUTPUT not in budgets[2:]
    assert calls > 2  # several map calls plus the reduce
    assert all(c.kwargs["require_complete"] is True for c in client.call.call_args_list)


def test_legacy_single_chunk_retries_with_larger_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one-chunk legacy request also retries once instead of failing.

    Args:
        monkeypatch: Environment patch fixture.
    """
    _legacy_env(monkeypatch)
    client = make_client()
    client.call.side_effect = [SummaryIncompleteError("length"), "Пересказ приключения"]
    assert (
        _generate_summary_compute("Герои открыли сундук и нашли карту.", "Шаблон.", client)
        == "Пересказ приключения"
    )
    assert _budgets(client) == [LEGACY_OUTPUT, LEGACY_RETRY_OUTPUT]


def test_legacy_reduce_retries_truncated_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated final reduction is retried with the larger budget.

    Args:
        monkeypatch: Environment patch fixture.
    """
    _legacy_env(monkeypatch)
    client = make_client()
    truncated = False

    def call(prompt: str, source: str, **kwargs) -> str:
        nonlocal truncated
        if "Это часть" in prompt:
            return "Часть саммари."
        if not truncated:
            truncated = True
            raise SummaryIncompleteError("length")
        return "Итоговый пересказ."

    client.call.side_effect = call
    assert _generate_summary_compute(LEGACY_TEXT, "Шаблон.", client) == "Итоговый пересказ."
    tail = client.call.call_args_list[-2:]
    assert _budgets(client)[-2:] == [LEGACY_OUTPUT, LEGACY_RETRY_OUTPUT]
    assert all("Это часть" not in c.args[0] for c in tail)


def test_legacy_non_retryable_truncation_raises_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A content filter verdict is final: one call, then the explicit error.

    Args:
        monkeypatch: Environment patch fixture.
    """
    _legacy_env(monkeypatch)
    client = make_client()
    client.call.side_effect = SummaryIncompleteError("content_filter", retryable=False)
    with pytest.raises(SummaryIncompleteError):
        _generate_summary_compute(LEGACY_TEXT, "Шаблон.", client)
    assert client.call.call_count == 1


def test_legacy_retry_runs_progress_hook_before_second_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation is checked before the retried call, not after it.

    Args:
        monkeypatch: Environment patch fixture.
    """
    _legacy_env(monkeypatch)
    client = make_client()
    stages: list[tuple[str, int, int]] = []

    def call(prompt: str, source: str, **kwargs) -> str:
        if len(stages) == 1:
            raise SummaryIncompleteError("length")
        return "Часть саммари."

    client.call.side_effect = call
    _generate_summary_compute(LEGACY_TEXT, "Шаблон.", client, progress=lambda *s: stages.append(s))
    assert stages[0][0] == "map" and stages[0][1] == 0  # hook before the first map call
    assert stages[1] == stages[0]  # the same unit's hook runs again before the retried call
    assert len([s for s in stages if s[0] == "map" and s[1] == 0]) == 2


# ---------------------------------------------------------------------------
# Context-length rejections: 400, 413 and 422 from the gateway
# ---------------------------------------------------------------------------


def _client_rejecting_with(status: int, message: str) -> LLMClient:
    """Build a real LLMClient whose transport raises the given API error.

    Args:
        status: HTTP status of the gateway rejection.
        message: Error message body.

    Returns:
        Client with a mocked OpenAI transport.
    """
    client = LLMClient(
        LLMClientConfig(api_key="test", model="timur_model", base_url="http://test/v1", max_retries=0)
    )
    client._client = MagicMock()
    request = httpx.Request("POST", "http://test/v1/chat/completions")
    response = httpx.Response(
        status,
        request=request,
        json={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }
        },
    )
    client._client.chat.completions.create.side_effect = APIStatusError(
        f"{status} {message}", response=response, body=None
    )
    return client


@pytest.mark.parametrize("status", [400, 413, 422])
def test_context_rejection_status_codes_raise_context_error(status: int) -> None:
    """An oversized prompt rejected with 413 or 422 takes the same fallback as 400.

    Args:
        status: HTTP status of the rejection.
    """
    client = _client_rejecting_with(status, "This model's maximum context length is 262144 tokens")
    with pytest.raises(SummaryContextError):
        client.call("Шаблон.", "текст", require_complete=True)


def test_unrelated_rejection_is_not_a_context_error() -> None:
    """A 400 about something else keeps the generic API error path."""
    client = _client_rejecting_with(400, "Invalid temperature")
    with pytest.raises(RuntimeError):
        client.call("Шаблон.", "текст", require_complete=True)


def test_context_rejection_without_require_complete_keeps_generic_error() -> None:
    """Consumers that do not ask for complete output are not mapped to SummaryContextError."""
    client = _client_rejecting_with(400, "This model's maximum context length is 262144 tokens")
    with pytest.raises(RuntimeError):
        client.call("Шаблон.", "текст")


# ---------------------------------------------------------------------------
# Discarded limits sources are logged, never silent (review finding F4, F8)
# ---------------------------------------------------------------------------


def _gateway_rows(rows: list) -> MagicMock:
    """Build a mocked httpx.get response carrying LiteLLM model rows.

    Args:
        rows: Value of the ``data`` field.

    Returns:
        Response mock.
    """
    response = MagicMock()
    response.json.return_value = {"data": rows}
    return MagicMock(return_value=response)


def _logged(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    """Return messages logged at the given level or above.

    Args:
        caplog: Log capture fixture.
        level: Minimum logging level.

    Returns:
        Formatted messages.
    """
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


def test_invalid_configured_values_are_logged(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    """An entry with unusable numbers is reported instead of silently disabling adaptive.

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    _legacy_env(monkeypatch)
    monkeypatch.setenv(
        "SUMMARY_MODEL_LIMITS",
        json.dumps({"timur_model": {"context_tokens": 393216, "input_tokens": 262144, "output_tokens": 400000}}),
    )
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "http://test", "test") is None
    msgs = _logged(caplog, logging.WARNING)
    assert len(msgs) == 1
    assert "SUMMARY_MODEL_LIMITS" in msgs[0] and "timur_model" in msgs[0]


def test_invalid_configured_json_logs_exactly_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """Broken JSON keeps its single diagnostic.

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "off")
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "not json")
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "http://test", "test") is None
    msgs = _logged(caplog, logging.WARNING)
    assert msgs == ["Invalid SUMMARY_MODEL_LIMITS configuration"]


def test_configured_entry_for_another_model_is_silent(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """Not configuring this model is a normal state, not a misconfiguration.

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "off")
    monkeypatch.setenv(
        "SUMMARY_MODEL_LIMITS",
        json.dumps({"gpt-4": {"context_tokens": 8000, "input_tokens": 8000, "output_tokens": 1000}}),
    )
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "http://test", "test") is None
    assert _logged(caplog, logging.WARNING) == []


def test_deployment_without_output_limit_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A matching deployment missing max_output_tokens is named before discovery is dropped.

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "on")
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "{}")
    rows = [
        {
            "model_name": "timur_model",
            "model_info": {"max_input_tokens": 262144, "max_tokens": 393216},
        }
    ]
    monkeypatch.setattr(httpx, "get", _gateway_rows(rows))
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "https://litellm.test/v1", "test") is None
    msgs = _logged(caplog, logging.WARNING)
    assert len(msgs) == 1
    assert "timur_model" in msgs[0] and "max_output_tokens" in msgs[0]


def test_unknown_strategy_and_metadata_mode_are_logged(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """Typos in the two switches are reported instead of quietly meaning auto/off.

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    monkeypatch.setenv("SUMMARY_STRATEGY", "legac")
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "aut")
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "{}")
    get = _gateway_rows([])
    monkeypatch.setattr(httpx, "get", get)
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "https://litellm.test/v1", "test") is None
    msgs = _logged(caplog, logging.WARNING)
    assert any("SUMMARY_STRATEGY" in m for m in msgs)
    assert any("SUMMARY_MODEL_METADATA" in m for m in msgs)
    get.assert_not_called()


def test_blank_switches_mean_defaults_silently(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """Blank values mean unset, as elsewhere in the app, without a warning.

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    monkeypatch.setenv("SUMMARY_STRATEGY", "   ")
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "")
    monkeypatch.setenv(
        "SUMMARY_MODEL_LIMITS",
        json.dumps({"timur_model": {"context_tokens": 393216, "input_tokens": 262144, "output_tokens": 131072}}),
    )
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "http://test", "test") == SummaryLimits(
            393216, 262144, 131072
        )
    assert _logged(caplog, logging.WARNING) == []


def test_non_root_base_url_path_is_logged(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    """A prefixed base_url says where the metadata probe goes (review finding F8).

    Args:
        monkeypatch: Environment patch fixture.
        caplog: Log capture fixture.
    """
    monkeypatch.setenv("SUMMARY_MODEL_METADATA", "on")
    monkeypatch.setenv("SUMMARY_MODEL_LIMITS", "{}")
    get = _gateway_rows([])
    monkeypatch.setattr(httpx, "get", get)
    with caplog.at_level(logging.INFO, logger="gigaam_transcriber.llm"):
        assert resolve_limits("timur_model", "https://litellm.example/api/v1", "test") is None
    assert get.call_args.args[0] == "https://litellm.example/api/model/info"
    assert any("model/info" in r.getMessage() for r in caplog.records)
