"""State machine of one Live ``pcm_stream_v2`` session (web side).

Owns everything that is specific to streaming: per-source sidecar sockets,
packet validation (tag, contiguous sequence, length), the 10-packet queues,
word numbering/time mapping, the 1 s commit loop and the pause/stop/resume
barriers. The router supplies the transport callbacks, so this module has no
FastAPI dependency.

Failure policy: any violation (overflow, gap, provider error, sidecar loss,
audio after a barrier) ends the session with an ``incomplete`` status. Already
committed text stays valid; pending preview words are never committed, nothing
is retried, dropped silently or spliced. The one exception is the idle timeout
of a reserved socket that never carried audio: nothing is lost, it is reopened.

Both sockets are held for the whole session by a keepalive task (``ping`` every
``keepalive_interval`` on every socket that carried no audio since the last tick).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from gigaam_transcriber.live_hints_models import ControlAckMessage, PreviewMessage, SourceWord
from gigaam_transcriber.live_stream_client import (
    MAX_PACKET_BYTES,
    MAX_PACKET_SAMPLES,
    SAMPLE_RATE,
    TEARDOWN_MESSAGE,
    SidecarError,
    SidecarStream,
    reap,
    with_timeout,
)
from gigaam_transcriber.ws_protocol import WsLimits

logger = logging.getLogger("dialogscribe-live-stream-session")

MAX_QUEUED_PACKETS = 10
COMMIT_INTERVAL_SECONDS = 1.0
DRAIN_TIMEOUT_SECONDS = 5.0
KEEPALIVE_INTERVAL_SECONDS = 60.0  # half of the sidecar's 120 s idle lease
SEQ_BYTES = 4
_TAG_FOR_SOURCE = {"mic": 1, "tab": 2}

_RUNNING = "running"
_PAUSED = "paused"
_STOPPED = "stopped"
_FAILED = "failed"


class StreamProtocolError(Exception):
    """A packet violated the v2 contract; the session is now incomplete."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class _Source:
    tag: int
    stream: SidecarStream | None = None
    queue: asyncio.Queue[bytes] = field(default_factory=lambda: asyncio.Queue(maxsize=MAX_QUEUED_PACKETS))
    sender: asyncio.Task | None = None
    next_seq: int = 0
    # Clocks of the current epoch (sidecar-relative) ...
    epoch_samples: int = 0
    epoch_words: int = 0
    last_sidecar_n: int | None = None
    # ... and the session-relative bases accumulated from closed epochs.
    base_samples: int = 0
    word_base: int = 0
    pending: list[SourceWord] = field(default_factory=list)
    pcm_since_ping: bool = False  # carried audio since the last keepalive tick


class LiveStreamSession:
    """One negotiated v2 session. Every method runs on the router's event loop.

    Callbacks: ``emit(dict)`` non-blocking (preview), ``await send(dict)``
    (acks), ``on_commit(tag, text, start, end, covered_word_n)`` for a committed
    segment and ``await on_failure(code, message)`` exactly once when the
    session ends incomplete.
    """

    def __init__(
        self,
        endpoint: str,
        sources: list[int],
        *,
        emit: Callable[[dict], Any],
        send: Callable[[dict], Awaitable[Any]],
        on_commit: Callable[..., Any],
        on_failure: Callable[[str, str], Awaitable[Any]],
        commit_interval: float = COMMIT_INTERVAL_SECONDS,
        drain_timeout: float = DRAIN_TIMEOUT_SECONDS,
        keepalive_interval: float = KEEPALIVE_INTERVAL_SECONDS,
        max_total_bytes: int | None = None,
    ) -> None:
        self._endpoint = endpoint
        # Both sockets are reserved for every session; ``sources`` only restricts input.
        self._sources = {tag: _Source(tag) for tag in (1, 2)}
        self._accepted = frozenset(sources)
        self._emit = emit
        self._send = send
        self._on_commit = on_commit
        self._on_failure = on_failure
        self._commit_interval = commit_interval
        self._drain_timeout = drain_timeout
        self._keepalive_interval = keepalive_interval
        # The same cumulative cap the v1 transport enforces (``WS_MAX_TOTAL_BYTES``).
        self._max_total_bytes = WsLimits.from_env().max_total_bytes if max_total_bytes is None else max_total_bytes
        self._audio_bytes = 0
        self.epoch = 0
        self.flow = _RUNNING
        self._barriers: set[asyncio.Task] = set()  # every live barrier, chained or not
        self._latest: asyncio.Task | None = None  # barrier the next one chains behind
        self._janitor: set[asyncio.Task] = set()
        self._committer: asyncio.Task | None = None
        self._keepalive: asyncio.Task | None = None
        self._failing: asyncio.Task | None = None
        self._closed = False

    @property
    def accepting_audio(self) -> bool:
        return not self._closed and self.flow == _RUNNING and not self._pending_barriers()

    def _pending_barriers(self) -> list[asyncio.Task]:
        """Barriers still running; a finished one may linger until its done-callback runs."""
        return [task for task in self._barriers if not task.done()]

    # ── lifecycle ──────────────────────────────────────────────

    async def start(self) -> None:
        """Open the first epoch; raises :class:`SidecarError` when refused."""
        try:
            await self._open_epoch()
        except BaseException:
            await self.aclose()
            raise
        if self._closed:
            # aclose() landed while the epoch was opening: release what it could not see
            # (sockets opened after it ran) and create nothing.
            await self.aclose()
            return
        self._committer = asyncio.create_task(self._commit_loop(), name="lh-stream-commit")
        self._keepalive = asyncio.create_task(self._keepalive_loop(), name="lh-stream-keepalive")

    async def aclose(
        self, pending: asyncio.CancelledError | None = None
    ) -> asyncio.CancelledError | None:
        """Release both leases; never flushes and never reports a failure.

        Safe inside a cancelled task: every socket and task is released first;
        the caller's own CancelledError (if any) is then returned for re-raising
        (same contract as :func:`~gigaam_transcriber.live_stream_client.reap`).
        """
        self._closed = True
        self.flow = _FAILED
        failing, self._failing = self._failing, None
        barriers, self._barriers = self._barriers, set()
        self._latest = None
        janitor, self._janitor = self._janitor, set()
        tasks = [*barriers, *janitor]
        if self._committer is not None:
            tasks.append(self._committer)
        self._committer = None
        if self._keepalive is not None:
            tasks.append(self._keepalive)
        self._keepalive = None
        tasks += [s.sender for s in self._sources.values() if s.sender is not None]
        for source in self._sources.values():
            source.sender = None
        for task in tasks:
            task.cancel(TEARDOWN_MESSAGE)
        try:
            for task in tasks:
                pending = await reap(task, cancel=False, pending=pending)
            if failing is not None and failing is not asyncio.current_task():
                pending = await reap(failing, cancel=False, pending=pending)
        finally:
            for source in self._sources.values():
                source.pending.clear()
                stream, source.stream = source.stream, None
                if stream is not None:
                    pending = await stream.close(pending)
        return pending

    async def _open_epoch(self) -> None:
        opened: list[_Source] = []
        try:
            for source in self._sources.values():
                await self._open_source(source)
                opened.append(source)
                source.sender = asyncio.create_task(self._send_loop(source), name="lh-stream-send")
        except BaseException as exc:
            # Opened sockets are rolled back even when we are being cancelled.
            pending: asyncio.CancelledError | None = None
            for source in opened:
                sender, source.sender = source.sender, None
                if sender is not None:
                    # A live sender parks on queue.get(): it must be cancelled, never just awaited.
                    sender.cancel(TEARDOWN_MESSAGE)
                    pending = await reap(sender, cancel=False, pending=pending)
                pending = await self._release(source, pending)
            if pending is not None:
                raise pending from exc
            raise exc from None

    async def _open_source(self, source: _Source) -> None:
        """Open (or reopen after a silent loss) one source socket."""
        tag = source.tag
        stream = SidecarStream(
            self._endpoint,
            on_words=lambda words, _tag=tag: self._on_words(_tag, words),
            on_failure=lambda exc, _tag=tag: self._stream_lost(_tag, exc),
        )
        await stream.open()
        source.stream = stream

    async def _stop_sender(self, source: _Source) -> None:
        """Cancel and reap the sender; re-raises if the caller is cancelled meanwhile."""
        sender, source.sender = source.sender, None
        if sender is None:
            return
        sender.cancel(TEARDOWN_MESSAGE)
        if (pending := await reap(sender, cancel=False)) is not None:
            raise pending

    async def _release(
        self, source: _Source, pending: asyncio.CancelledError | None = None
    ) -> asyncio.CancelledError | None:
        stream, source.stream = source.stream, None
        return await stream.close(pending) if stream is not None else pending

    async def _close_stream(self, source: _Source) -> None:
        """Release one lease outside cleanup; re-raises if cancelled meanwhile."""
        pending = await self._release(source)
        if pending is not None:
            raise pending

    # ── audio in (receive loop; never blocks) ──────────────────

    def accept(self, source_name: str | None, audio: bytes) -> None:
        """Validate one binary frame ``[tag][u32 LE seq][PCM16LE]`` and queue it."""
        if self._closed or self.flow == _FAILED:
            return
        try:
            tag, pcm = self._validate(_TAG_FOR_SOURCE.get(source_name or "", 0), audio)
        except StreamProtocolError as exc:
            self._fail(exc.code, exc.message)
            return
        try:
            self._sources[tag].queue.put_nowait(pcm)
        except asyncio.QueueFull:
            self._fail("overflow", f"source {tag}: more than {MAX_QUEUED_PACKETS} packets queued")

    def _validate(self, tag: int, audio: bytes) -> tuple[int, bytes]:
        if not self.accepting_audio:
            raise StreamProtocolError("audio_gap", "audio received after a pause/stop barrier until resume ack")
        if tag not in self._accepted:
            raise StreamProtocolError("audio_gap", f"audio source tag {tag} is not configured for this session")
        if len(audio) > SEQ_BYTES + MAX_PACKET_BYTES:
            raise StreamProtocolError(
                "audio_gap", f"source {tag}: audio frame exceeds {SEQ_BYTES + MAX_PACKET_BYTES} bytes"
            )
        if len(audio) < SEQ_BYTES:
            raise StreamProtocolError("audio_gap", "audio frame too short for a sequence number")
        self._audio_bytes += len(audio)
        if self._audio_bytes > self._max_total_bytes:
            raise StreamProtocolError(
                "overflow", f"source {tag}: cumulative audio cap of {self._max_total_bytes} bytes exceeded"
            )
        seq = int.from_bytes(audio[:SEQ_BYTES], "little")
        pcm = audio[SEQ_BYTES:]
        samples = len(pcm) // 2
        if len(pcm) % 2 or not 1 <= samples <= MAX_PACKET_SAMPLES:
            raise StreamProtocolError(
                "audio_gap", f"source {tag}: packet must hold 1..{MAX_PACKET_SAMPLES} PCM16 samples"
            )
        source = self._sources[tag]
        if seq != source.next_seq:
            raise StreamProtocolError(
                "audio_gap", f"source {tag}: sequence gap (expected {source.next_seq}, got {seq})"
            )
        source.next_seq += 1
        return tag, pcm

    async def _send_loop(self, source: _Source) -> None:
        try:
            while True:
                pcm = await source.queue.get()
                try:
                    source.epoch_samples += len(pcm) // 2
                    if source.stream is None:
                        await self._open_source(source)  # reserved socket that idled out before first use
                    await source.stream.send_pcm(pcm)
                    source.pcm_since_ping = True
                finally:
                    source.queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - any sender fault (incl. a refused reopen) is terminal
            self._fail("provider_error", f"source {source.tag}: {type(exc).__name__}: {exc}")

    # ── words out (sidecar reader) ─────────────────────────────

    def _on_words(self, tag: int, words: list[dict[str, Any]]) -> None:
        """Renumber sidecar words and map them onto the session clock.

        Sidecar times are relative to the epoch's connection, so the source's
        sample clock carried across epochs is added before clamping."""
        if self._closed or self.flow == _FAILED:
            return
        source = self._sources[tag]
        offset = source.base_samples / SAMPLE_RATE
        limit = offset + source.epoch_samples / SAMPLE_RATE
        preview: list[SourceWord] = []
        for word in words:
            n = word["n"]
            if source.last_sidecar_n is not None and n <= source.last_sidecar_n:
                self._fail("provider_error", f"source {tag}: sidecar word number {n} is not monotonic")
                return
            source.last_sidecar_n = n
            end = min(offset + max(word["end"], 0.0), limit)
            item = SourceWord(
                n=source.word_base + source.epoch_words,
                text=word["text"],
                start=min(offset + max(word["start"], 0.0), end),
                end=end,
            )
            source.epoch_words += 1
            source.pending.append(item)
            preview.append(item)
        if preview:
            self._emit(PreviewMessage(source=tag, epoch=self.epoch, words=preview).model_dump())

    # ── commit ─────────────────────────────────────────────────

    async def _commit_loop(self) -> None:
        while True:
            await asyncio.sleep(self._commit_interval)
            try:
                await self.commit_pending()
            except Exception:
                logger.exception("live stream commit failed")

    async def commit_pending(self) -> None:
        """Move every pending word into one committed segment per source."""
        for source in self._sources.values():
            if source.pending:
                words, source.pending = source.pending, []
                result = self._commit(source, words)
                if inspect.isawaitable(result):
                    await result

    def _commit(self, source: _Source, words: list[SourceWord]) -> Any:
        text = " ".join(w.text for w in words if w.text.strip())
        if text:
            return self._on_commit(source.tag, text, words[0].start, words[-1].end, words[-1].n)
        return None

    async def _keepalive_loop(self) -> None:
        """Hold both leases for the whole session.

        Per tick, every open socket that carried no PCM since the previous tick gets
        a ``ping``; sockets being flushed or reopened are left alone. A ping that
        cannot be sent is a sidecar loss like any other.
        """
        while True:
            await asyncio.sleep(self._keepalive_interval)
            if self._closed or self.flow == _FAILED:
                return
            quiet = not self._pending_barriers()  # a barrier flushes and closes sockets
            for source in self._sources.values():
                sent, source.pcm_since_ping = source.pcm_since_ping, False
                stream = source.stream
                if sent or not quiet or stream is None or stream.flushing:
                    continue
                try:
                    await stream.ping()
                except asyncio.CancelledError:
                    raise
                except SidecarError as exc:
                    self._fail("provider_error", f"source {source.tag}: keepalive failed: sidecar {exc.code}: {exc}")
                    return
                except Exception as exc:  # noqa: BLE001 - keepalive fault is a sidecar loss
                    self._fail(
                        "provider_error", f"source {source.tag}: keepalive failed: {type(exc).__name__}: {exc}"
                    )
                    return

    # ── control barriers (FIFO) ────────────────────────────────

    def submit(self, kind: str) -> None:
        """Queue ``pause``/``stop``/``resume`` behind any barrier already queued."""
        if self._closed or self.flow == _FAILED or kind not in ("pause", "stop", "resume"):
            return
        if self.flow == _STOPPED and kind != "stop":
            return  # ``stop`` is terminal: later pause/resume frames are ignored, never acked
        previous, self._latest = self._latest, None
        barrier = asyncio.create_task(self._chain(previous, kind), name=f"lh-stream-{kind}")
        self._latest = barrier
        self._barriers.add(barrier)
        barrier.add_done_callback(self._barriers.discard)

    async def _chain(self, previous: asyncio.Task | None, kind: str) -> None:
        if previous is not None and (pending := await reap(previous, cancel=False)) is not None:
            raise pending
        if self._closed or self.flow == _FAILED:
            return
        try:
            await with_timeout(self._run_barrier(kind), self._drain_timeout)
        except TimeoutError:
            self._fail("provider_error", f"{kind} barrier timed out after {self._drain_timeout}s")
        except Exception as exc:  # noqa: BLE001 - refused connect, protocol fault... all terminal
            self._fail("provider_error", f"{kind} barrier failed: {type(exc).__name__}: {exc}")

    async def _run_barrier(self, kind: str) -> None:
        if self.flow == _STOPPED and kind != "stop":
            return  # queued before ``stop`` completed; ``stop`` is terminal
        if kind == "resume":
            if self.flow != _PAUSED:
                return
            self.epoch += 1
            for source in self._sources.values():
                source.next_seq = 0
            await self._open_epoch()
            self.flow = _RUNNING
            await self._send(ControlAckMessage(type="resumed", epoch=self.epoch).model_dump())
            return

        if self.flow == (_PAUSED if kind == "pause" else _STOPPED):
            return
        if self.flow == _RUNNING:
            await self._drain_and_flush()
        await self.commit_pending()
        self.flow = _PAUSED if kind == "pause" else _STOPPED
        ack = "paused" if kind == "pause" else "stopped"
        await self._send(ControlAckMessage(type=ack, epoch=self.epoch).model_dump())

    async def _drain_and_flush(self) -> None:
        """Drain both queues in order, flush every open stream, then close the epoch."""
        for source in self._sources.values():
            await source.queue.join()
        open_sources = [s for s in self._sources.values() if s.stream is not None]
        # return_exceptions: every sibling flush is awaited to the end before the first error is raised.
        results = await asyncio.gather(*(s.stream.flush() for s in open_sources), return_exceptions=True)
        for source, result in zip(open_sources, results, strict=True):
            if isinstance(result, BaseException):
                raise result
            if result.samples != source.epoch_samples or result.words != source.epoch_words:
                raise SidecarError(
                    "mismatch",
                    f"source {source.tag}: sidecar accounted {result.samples} samples /"
                    f" {result.words} words for {source.epoch_samples} / {source.epoch_words} sent",
                )
        for source in self._sources.values():
            if source.stream is not None:
                await self._close_stream(source)
            await self._stop_sender(source)
            source.base_samples += source.epoch_samples
            source.word_base += source.epoch_words
            source.epoch_samples = source.epoch_words = 0
            source.last_sidecar_n = None

    # ── failure ────────────────────────────────────────────────

    def _stream_lost(self, tag: int, exc: SidecarError) -> None:
        """A sidecar socket died. Only the idle timeout of a never-used socket is survivable."""
        if self._closed or self.flow == _FAILED:
            return
        source = self._sources[tag]
        message = f"source {tag}: sidecar {exc.code}: {exc}"
        if exc.code == "idle" and source.epoch_samples == 0 and source.queue.empty():
            # A reserved socket that idled out before first use (a sidecar without keepalive):
            # nothing is lost, the session goes on and the first packet reopens it.
            logger.info("live stream socket released before first use: %s", message)
            dead, source.stream = source.stream, None
            if dead is not None:
                janitor = asyncio.create_task(dead.close(), name="lh-stream-janitor")
                self._janitor.add(janitor)
                janitor.add_done_callback(self._janitor.discard)
            return
        self._fail("provider_error", message)

    def _fail(self, code: str, message: str) -> None:
        """Idempotent: first caller wins, pending words are dropped, not committed."""
        if self._closed or self.flow == _FAILED:
            return
        self.flow = _FAILED
        logger.warning("live stream ended incomplete: %s (%s)", code, message)
        self._failing = asyncio.create_task(self._tear_down(code, message), name="lh-stream-fail")

    async def _tear_down(self, code: str, message: str) -> None:
        try:
            if (pending := await self.aclose()) is not None:
                raise pending
            await self._on_failure(code, message)
        except Exception:
            logger.exception("live stream failure delivery failed")
