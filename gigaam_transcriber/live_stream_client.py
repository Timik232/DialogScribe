"""Web-side client of the private native-ASR sidecar (``services/live-asr``).

Contract (one socket per source per epoch):

- ``GET /healthz`` -> ``200 {"ready": true}`` once the model is warm.
- ``WS /internal/v1/stream``: the server sends ``{"type": "ready", "stream_id": N}``
  or ``{"type": "refused", "reason": "capacity"}`` + close 4429.
- Client sends binary PCM16LE mono 16 kHz (even length, 2..3200 bytes).
- Server sends ``{"type": "delta", "words": [{"n", "text", "start", "end"}]}`` with a
  per-connection monotonic ``n`` and seconds since the socket opened.
- Client text ``{"type": "flush"}`` -> remaining deltas -> ``{"type": "done",
  "samples": int, "words": int}`` -> close 1000.
- Client text ``{"type": "ping"}`` (additive keepalive) resets the sidecar's idle
  deadline; nothing is answered and no audio is fed.
- ``{"type": "error", "code": ...}`` + close 4413 is a terminal failure.

Env: ``LIVE_ASR_MODE`` (``window`` default | ``stream``), ``LIVE_ASR_ENDPOINT``
(default ``ws://live-asr:8080``), ``LIVE_ASR_CANARY_USER_ID`` (empty -> everybody).
No secrets; audio and tokens stay in memory and are never logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger("dialogscribe-live-stream-client")

AUDIO_PROTOCOL = "pcm_stream_v2"
STREAM_PROTOCOL_VERSION = 2
PACKET_MS = 100
SAMPLE_RATE = 16000
MAX_PACKET_SAMPLES = 1600
MAX_PACKET_BYTES = MAX_PACKET_SAMPLES * 2
STREAM_PATH = "/internal/v1/stream"
PING_FRAME = json.dumps({"type": "ping"})
CLOSE_STREAM_UNAVAILABLE = 4420
MODE_WINDOW = "window"
MODE_STREAM = "stream"
MODE_PAUSES = "pauses"

OPEN_TIMEOUT_SECONDS = 5.0
HEALTH_TIMEOUT_SECONDS = 2.0
# Upper bound on the closing handshake; a dead sidecar must not hold a lease.
CLOSE_TIMEOUT_SECONDS = 1.0


class SidecarError(Exception):
    """Sidecar refused or failed a stream; ``code`` is the reported error code."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class SidecarSettings:
    """Read from the process environment per connection; a mode change needs a web restart."""

    mode: str = MODE_WINDOW
    endpoint: str = "ws://live-asr:8080"
    canary_user_id: str = ""

    @classmethod
    def from_env(cls) -> SidecarSettings:
        raw_mode = os.getenv("LIVE_ASR_MODE", MODE_WINDOW).strip().lower() or MODE_WINDOW
        return cls(
            mode=raw_mode if raw_mode in (MODE_WINDOW, MODE_STREAM, MODE_PAUSES) else MODE_WINDOW,
            endpoint=os.getenv("LIVE_ASR_ENDPOINT", "ws://live-asr:8080").strip()
            or "ws://live-asr:8080",
            canary_user_id=os.getenv("LIVE_ASR_CANARY_USER_ID", "").strip(),
        )

    def eligible(self, user_id: str) -> bool:
        """Wire rule: ``stream``/``pauses`` modes only, and only the canary user when one is set."""
        if self.mode not in (MODE_STREAM, MODE_PAUSES):
            return False
        return not self.canary_user_id or self.canary_user_id == user_id


def _base_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    return re.sub(r"^wss?://", lambda m: "https://" if m.group(0) == "wss://" else "http://", base)


def healthz_url(endpoint: str) -> str:
    return _base_url(endpoint) + "/healthz"


def stream_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    if re.match(r"^https?://", base):
        base = re.sub(r"^http", "ws", base)
    elif not re.match(r"^wss?://", base):
        base = "ws://" + base
    return base + STREAM_PATH


TEARDOWN_MESSAGE = "dialogscribe: task teardown"


async def reap(
    task: asyncio.Task, cancel: bool = True, pending: asyncio.CancelledError | None = None
) -> asyncio.CancelledError | None:
    """Cancel ``task`` (unless ``cancel=False``) and wait for it; never raises.

    Returns the CancelledError the *caller* must re-raise once its own cleanup is
    finished (``pending`` if one was already recorded), or None when the caller was
    not cancelled. The child is awaited through :func:`asyncio.wait`, never with
    ``await task``: the child's own cancellation does not surface here, so a
    CancelledError caught below can only be the caller's (on 3.10 the cancel
    message is lost at the task boundary, which makes ``await task`` ambiguous).
    It is not ``asyncio.gather`` either: gather re-raises the child's errors and
    turns the caller's cancellation into a message-less CancelledError that anyio
    (Starlette) refuses to swallow, letting it escape the application's scope.
    """
    if cancel and not task.done():
        task.cancel(TEARDOWN_MESSAGE)
    try:
        await asyncio.wait({task})
    except asyncio.CancelledError as exc:
        return pending or exc
    if not task.cancelled():
        task.exception()  # retrieved: no "exception was never retrieved" at garbage collection
    return pending


async def with_timeout(awaitable: Any, seconds: float) -> Any:
    """``asyncio.timeout`` equivalent that also runs on Python 3.10.

    The child is reaped (never ``gather``ed) when the caller is cancelled, and a
    timeout is reported even if the child swallowed its cancellation and then
    finished normally, which ``asyncio.wait_for`` on 3.10 would misreport.
    """
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
    except asyncio.CancelledError:
        await reap(task)
        raise
    if task not in done:
        await reap(task)
        raise TimeoutError(f"timed out after {seconds:g}s")
    return task.result()


async def close_socket(ws: Any, pending: asyncio.CancelledError | None = None) -> asyncio.CancelledError | None:
    """Close a sidecar socket; same return contract as :func:`reap`.

    The handshake is bounded by ``close_timeout`` and is finished even when the
    caller is cancelled (repeatedly), so the library's async generators always
    complete before the session task ends.
    """
    closing = asyncio.ensure_future(ws.close())
    while not closing.done():
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError as exc:
            pending = pending or exc
        except Exception:
            break
    if not closing.cancelled() and closing.exception() is not None:  # retrieve: no "never retrieved" log
        pass
    return pending


def _fetch_ready(url: str, timeout: float) -> bool:
    # Explicitly proxy-free: the sidecar is a private LAN service.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        if response.status != 200:
            return False
        body = response.read(4096)
    return json.loads(body).get("ready") is True


async def sidecar_ready(endpoint: str, *, timeout: float = HEALTH_TIMEOUT_SECONDS) -> bool:
    """Readiness is probed, never inferred from configuration."""
    url = healthz_url(endpoint)
    try:
        return await asyncio.to_thread(_fetch_ready, url, timeout)
    except (OSError, ValueError):
        logger.info("live-asr healthz probe failed for %s", url)
        return False


def _finite(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    return number if math.isfinite(number) else default


def parse_words(raw: Any) -> list[dict[str, Any]]:
    """Normalise a delta ``words`` list; a malformed entry raises ``SidecarError``."""
    if not isinstance(raw, list):
        raise SidecarError("provider_error", "delta.words is not a list")
    words: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or isinstance(item.get("n"), bool) or not isinstance(item.get("n"), int):
            raise SidecarError("provider_error", "delta word without integer n")
        words.append(
            {
                "n": item["n"],
                "text": item.get("text") if isinstance(item.get("text"), str) else "",
                "start": _finite(item.get("start")),
                "end": _finite(item.get("end")),
            }
        )
    return words


@dataclass(frozen=True)
class FlushResult:
    samples: int
    words: int


class SidecarStream:
    """One source socket. ``on_words`` is called for every delta, ``on_failure``
    exactly once when the stream dies without a completed flush."""

    def __init__(
        self,
        endpoint: str,
        *,
        on_words: Any = None,
        on_failure: Any = None,
        open_timeout: float = OPEN_TIMEOUT_SECONDS,
    ) -> None:
        self._url = stream_url(endpoint)
        self._on_words = on_words
        self._on_failure = on_failure
        self._open_timeout = open_timeout
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._flush: asyncio.Future[FlushResult] | None = None
        self._closing = False
        self.stream_id: int | None = None
        self.flushed = False

    @property
    def closed(self) -> bool:
        return self._ws is None

    @property
    def flushing(self) -> bool:
        """A ``flush`` was sent and ``done`` has not arrived yet."""
        return self._flush is not None

    async def open(self) -> None:
        ws = await connect(
            self._url, open_timeout=self._open_timeout, close_timeout=CLOSE_TIMEOUT_SECONDS, proxy=None
        )
        try:
            first = await with_timeout(ws.recv(), self._open_timeout)
            frame = self._decode(first)
            kind = frame.get("type")
            if kind == "ready":
                self.stream_id = frame.get("stream_id")
            elif kind == "refused":
                raise SidecarError("refused", f"sidecar refused the stream: {frame.get('reason')}")
            else:
                raise SidecarError("provider_error", "expected ready from sidecar")
        except BaseException:
            await close_socket(ws)
            raise
        self._ws = ws
        self._reader = asyncio.create_task(self._read(), name="lh-sidecar-reader")

    async def send_pcm(self, pcm: bytes) -> None:
        if self._ws is None:
            raise SidecarError("closed", "sidecar stream is not open")
        try:
            await self._ws.send(pcm)
        except ConnectionClosed as exc:
            raise SidecarError("closed", f"sidecar stream closed: {exc}") from exc

    async def flush(self) -> FlushResult:
        """Ask for the tail; resolves on ``done`` after every remaining delta."""
        if self._ws is None:
            raise SidecarError("closed", "sidecar stream is not open")
        loop = asyncio.get_running_loop()
        self._flush = loop.create_future()
        try:
            await self._ws.send(json.dumps({"type": "flush"}))
            return await self._flush
        except ConnectionClosed as exc:
            raise SidecarError("closed", f"sidecar stream closed: {exc}") from exc
        finally:
            self._flush = None

    async def ping(self) -> None:
        """Keepalive: resets the sidecar's idle lease. Nothing is answered or fed.

        A socket that is being released on our side is skipped; a dead one raises
        like any other send.
        """
        ws = self._ws
        if ws is None or self._closing:
            return
        try:
            await ws.send(PING_FRAME)
        except ConnectionClosed as exc:
            if self._closing:
                return
            raise SidecarError("closed", f"sidecar stream closed: {exc}") from exc

    async def close(self, pending: asyncio.CancelledError | None = None) -> asyncio.CancelledError | None:
        """Release the lease (idempotent). Same return contract as :func:`reap`."""
        self._closing = True
        ws, self._ws = self._ws, None
        reader, self._reader = self._reader, None
        # A reader releasing its own dead socket (janitor) must never cancel/await itself.
        own = reader is asyncio.current_task()
        if reader is not None and not own:
            reader.cancel()
        if ws is not None:
            pending = await close_socket(ws, pending)
        if reader is not None and not own:
            pending = await reap(reader, cancel=False, pending=pending)
        return pending
    @staticmethod
    def _decode(message: Any) -> dict[str, Any]:
        if isinstance(message, bytes):
            raise SidecarError("provider_error", "binary frame from sidecar")
        try:
            frame = json.loads(message)
        except (TypeError, ValueError):
            frame = None
        if not isinstance(frame, dict):
            raise SidecarError("provider_error", "undecodable frame from sidecar")
        return frame

    async def _read(self) -> None:
        ws = self._ws
        failure: SidecarError | None = None
        try:
            async for message in ws:
                frame = self._decode(message)
                kind = frame.get("type")
                if kind == "delta":
                    words = parse_words(frame.get("words"))
                    if words and self._on_words is not None:
                        self._on_words(words)
                elif kind == "done":
                    self.flushed = True
                    if self._flush is not None and not self._flush.done():
                        self._flush.set_result(
                            FlushResult(
                                samples=frame.get("samples") if isinstance(frame.get("samples"), int) else -1,
                                words=frame.get("words") if isinstance(frame.get("words"), int) else -1,
                            )
                        )
                elif kind == "error":
                    raise SidecarError(str(frame.get("code") or "provider_error"), "sidecar reported an error")
                else:
                    logger.debug("ignoring sidecar frame type=%s", kind)
            if not self.flushed:
                raise SidecarError("closed", "sidecar closed the stream before flush")
        except ConnectionClosed as exc:
            if not (self.flushed and exc.rcvd is not None and exc.rcvd.code == 1000):
                raise SidecarError("closed", f"sidecar stream closed: {exc}") from exc
        except SidecarError as exc:
            failure = exc  # keep the sidecar's terminal code for on_failure
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - any reader fault is terminal
            failure = SidecarError("provider_error", f"sidecar reader failed: {exc}")
            raise failure from exc
        finally:
            if failure is None and not self.flushed and not self._closing:
                failure = SidecarError("closed", "sidecar stream ended without done")
            if self._flush is not None and not self._flush.done():
                self._flush.set_exception(failure or SidecarError("provider_error", "flush did not complete"))
            if failure is not None and self._on_failure is not None:
                self._on_failure(failure)
