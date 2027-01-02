"""Context-aware planning for summary requests, independent of other LLM flows."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx
import tiktoken

from gigaam_transcriber.context_utils import estimate_tokens

logger = logging.getLogger("gigaam_transcriber.llm")
CHAT_RESERVE = 256
MAP_CHUNK_TOKENS = 32_768


@dataclass(frozen=True)
class SummaryLimits:
    """Conservative limits for one model or routing group."""

    context_tokens: int
    input_tokens: int
    output_tokens: int

    def text_budget(self, prompt: str, model: str, output: int) -> int:
        """Budget source text after reserving the prompt and output, including reasoning."""
        return max(
            0,
            min(self.input_tokens, self.context_tokens - output)
            - token_count(prompt, model)
            - CHAT_RESERVE,
        )


def token_count(text: str, model: str) -> int:
    """Estimate token usage with a margin for tokenizer differences."""
    try:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        count = len(encoding.encode_ordinary(text))
    except Exception:
        count = max(estimate_tokens(text), (len(text.encode("utf-8")) + 1) // 2)
    # Includes the existing estimator's 10% margin plus 15% for routing/tokenizer drift.
    return (count * 127 + 99) // 100


def _positive(value: object) -> int:
    return value if type(value) is int and value > 0 else 0


def _configured_limits(model: str) -> SummaryLimits | None:
    """Look up limits by exact routing alias."""
    try:
        configured = json.loads(os.getenv("SUMMARY_MODEL_LIMITS") or "{}")
        if not isinstance(configured, dict):
            raise TypeError("SUMMARY_MODEL_LIMITS must be a JSON object")
        entry = configured.get(model)
        if entry is None:
            return None
        if not isinstance(entry, dict):
            logger.warning("SUMMARY_MODEL_LIMITS entry for %s ignored: expected an object", model)
            return None
        total = _positive(entry.get("context_tokens"))
        inp = _positive(entry.get("input_tokens"))
        out = _positive(entry.get("output_tokens"))
        if total and inp and out and out < total:
            return SummaryLimits(total, min(inp, total), out)
        logger.warning(
            "SUMMARY_MODEL_LIMITS entry for %s ignored: context_tokens, input_tokens and "
            "output_tokens must be positive integers and output_tokens below context_tokens",
            model,
        )
    except (ValueError, AttributeError, TypeError):
        logger.warning("Invalid SUMMARY_MODEL_LIMITS configuration")
    return None


def _gateway_limits(model: str, base_url: str, api_key: str) -> SummaryLimits | None:
    """Find limits safe across deployments using the application key, never an admin key."""
    if not isinstance(base_url, str) or not isinstance(api_key, str):
        return None
    url = urlsplit(base_url)
    mode = (os.getenv("SUMMARY_MODEL_METADATA") or "").strip().lower() or "auto"
    if mode not in ("auto", "on", "off"):
        logger.warning("Unknown SUMMARY_MODEL_METADATA=%r; metadata lookup disabled", mode)
        return None
    if mode == "off" or not api_key:
        return None
    if mode == "auto" and not (url.hostname or "").startswith("litellm."):
        return None
    if url.scheme not in ("http", "https") or not url.hostname:
        return None
    if url.username or url.password or url.query or url.fragment:
        return None
    path = url.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    if path:
        # LiteLLM serves /model/info at the root, so a prefixed endpoint is a guess.
        logger.info("Summary model metadata: base_url path %r; probing %s/model/info", url.path, path)
    endpoint = urlunsplit((url.scheme, url.netloc, path + "/model/info", "", ""))
    try:
        response = httpx.get(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=3.0,
            follow_redirects=False,
        )
        response.raise_for_status()
        rows = response.json()["data"]
        matches = [row for row in rows if row.get("model_name") == model]
        limits = []
        for row in matches:
            info = row.get("model_info") or {}
            inp = _positive(info.get("max_input_tokens"))
            out = _positive(info.get("max_output_tokens"))
            # LiteLLM max_tokens may denote completion, not total context.
            # In absence of explicit total, the input limit is a safe total cap.
            total = (
                _positive(info.get("max_context_tokens"))
                or _positive(info.get("max_model_len"))
                or inp
            )
            if not inp or not out or total <= 1:
                logger.warning(
                    "Summary model metadata for %s ignored: a deployment lacks "
                    "max_input_tokens/max_output_tokens",
                    model,
                )
                return None
            limits.append(SummaryLimits(total, min(inp, total), out))
        if limits:
            return SummaryLimits(
                min(x.context_tokens for x in limits),
                min(x.input_tokens for x in limits),
                min(x.output_tokens for x in limits),
            )
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        logger.info("Summary model metadata unavailable | model=%s", model)
    return None


def resolve_limits(model: str, base_url: str, api_key: str) -> SummaryLimits | None:
    """Use the stricter configured or discovered limits, or None for legacy behavior."""
    strategy = (os.getenv("SUMMARY_STRATEGY") or "").strip().lower() or "auto"
    if strategy not in ("auto", "legacy"):
        logger.warning("Unknown SUMMARY_STRATEGY=%r; using auto", strategy)
    if strategy == "legacy":
        return None
    configured = _configured_limits(model)
    discovered = _gateway_limits(model, base_url, api_key)
    if configured and discovered:
        return SummaryLimits(
            min(configured.context_tokens, discovered.context_tokens),
            min(configured.input_tokens, discovered.input_tokens),
            min(configured.output_tokens, discovered.output_tokens),
        )
    return discovered or configured


def split_bounded(text: str, budget: int, model: str) -> list[str]:
    """Split within the estimated token budget, preferring utterance boundaries.

    Joining the chunks must reproduce the input exactly.

    Raises:
        ValueError: No positive budget or no character can fit.
    """
    if budget <= 0:
        raise ValueError("No context budget for summary input")
    if not text:
        return []
    if token_count(text, model) <= budget:
        return [text]
    # Keep delimiters, including timestamp/diarization line breaks.
    units = re.split(r"(?<=[.!?])(?=\s)|(?<=\n)", text)
    chunks: list[str] = []
    pending: list[str] = []
    pending_count = 0

    def emit(unit: str) -> None:
        """Prefer a space near the cut point, falling back to a character boundary."""
        while unit:
            if token_count(unit, model) <= budget:
                chunks.append(unit)
                break
            lo, hi = 0, len(unit)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if token_count(unit[:mid], model) <= budget:
                    lo = mid
                else:
                    hi = mid
            if not lo:
                raise ValueError("Summary input cannot fit into context budget")
            boundary = unit.rfind(" ", lo * 3 // 4, lo)
            if boundary >= 0 and token_count(unit[: boundary + 1], model) <= budget:
                lo = boundary + 1
            chunks.append(unit[:lo])
            unit = unit[lo:]

    def flush() -> None:
        """Recheck the joined text because token counts need not be additive."""
        nonlocal pending_count
        if pending:
            emit("".join(pending))
            pending.clear()
            pending_count = 0

    for unit in units:
        if not unit:
            continue
        size = token_count(unit, model)
        if size > budget:
            flush()
            emit(unit)
            continue
        if pending and pending_count + size > budget:
            flush()
        pending.append(unit)
        pending_count += size
    flush()
    return chunks
