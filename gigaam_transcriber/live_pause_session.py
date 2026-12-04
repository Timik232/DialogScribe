"""Live ``pcm_stream_v2`` session that commits on pauses with the regular (offline) ASR model.

No sidecar and no streaming decoder. Every source keeps the PCM16 received since its last commit:

* once per ``preview_interval`` the whole buffer is decoded through the ASR provider and sent as a
  draft that *replaces* the previous draft of that source (``PreviewMessage.replace``), so a growing
  phrase is re-read with its full left context instead of being stitched word by word;
* the buffer is committed — decoded whole, with full attention context — when a pause of
  ``min_pause_ms`` follows at least ``min_segment_ms`` of audio, when a pause lasts three times
  that (whatever was said is committed short), or when the buffer reaches ``max_segment_ms``
  (cut in the middle of a pause that runs into the cap, else at the quietest frame of the last
  five seconds).

Committed text is the only thing that reaches transcript, hints and save, exactly like the commits
of :class:`~gigaam_transcriber.live_stream_session.LiveStreamSession`; drafts never do.


Nothing waits on the provider inside the loop that takes packets: every draft and every commit is
decoded in a task of its own (one per source at a time), so a slow answer never lets the packet
queue overflow, and a ``pause``/``stop`` barrier first waits for the call in flight: it never
commits the same audio twice and never commits under a draft that is still being decoded.

Quiet/loud is the rule of the adapter's pause splitter (``app/pause_split.py``), fed with the last
15 s of 10 ms frame levels instead of a whole upload: an Otsu split into quiet and loud classes
gives the floor (10th percentile when at least a tenth of the frames are quiet, else the quiet
class mean), the threshold sits 35 % of the way from that floor to the 90th percentile, dips
shorter than 150 ms inside speech are closed and speech islands shorter than 80 ms are dropped.
When the classes lie closer than ``min_range_db`` no frame counts as a pause and only the cap
commits; when additionally the 90th percentile is below -70 dBFS there is no signal at all. Levels
are relative on purpose: far-field speech sits around -55 dBFS and must not read as silence. The
buffer is never trimmed: pieces concatenate back to the audio exactly, as in offline splitting.
Buffers without a single frame of speech are dropped at the cap, never decoded.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import wave
from array import array
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from gigaam_transcriber.live_hints_models import ControlAckMessage, PreviewMessage, SourceWord
from gigaam_transcriber.live_stream_client import (
    MAX_PACKET_BYTES,
    MAX_PACKET_SAMPLES,
    reap,
    with_timeout,
)
from gigaam_transcriber.live_stream_session import (
    MAX_QUEUED_PACKETS,
    SEQ_BYTES,
    StreamProtocolError,
)

logger = logging.getLogger("dialogscribe-live-pause-session")

SAMPLE_RATE = 16000
FRAME_MS = 10
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 160
FRAME_BYTES = FRAME_SAMPLES * 2
LEVEL_WINDOW_FRAMES = 15 * 1000 // FRAME_MS  # 15 s of 10 ms levels carry across commits
LEVEL_FLOOR_DB = -90.0  # digital silence and anything quieter share one bin
LEVEL_WARMUP_FRAMES = 50  # half a second of levels before any quiet/loud decision
THRESHOLD_FRACTION = 0.35
CLOSE_GAP_MS = 150  # quieter dips shorter than this inside speech are not pauses
ISLAND_MS = 80  # speech runs shorter than this are clicks, not speech
SILENCE_CEILING_DB = -70.0  # a 90th percentile below this is no signal at all
SHORT_PAUSE_MS = 100  # shortest pause accepted for a cap cut
MIN_SPEECH_MS = 300  # less speech than this is not decoded when the cap forces the cut
MIN_PIECE_MS = 300
MIN_PREVIEW_MS = 500
DECODE_TIMEOUT_SECONDS = 10.0
RETRY_COOLDOWN_SECONDS = 2.0
BARRIER_TIMEOUT_SECONDS = 15.0
REPORT_TIMEOUT_SECONDS = 5.0  # how long close waits for a failure's last word
SEARCH_MS = 5000  # a cap cut looks back this far for the quietest frame

_RUNNING = "running"
_PAUSED = "paused"
_STOPPED = "stopped"
_FAILED = "failed"
_TAG_FOR_SOURCE = {"mic": 1, "tab": 2}


def _env_float(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(os.getenv(name, "").strip() or default)
    except ValueError:
        logger.warning("%s is not a number; using %s", name, default)
        value = default
    return min(high, max(low, value))


def _env_int(name: str, default: int, low: int, high: int) -> int:
    return int(round(_env_float(name, float(default), float(low), float(high))))


@dataclass(frozen=True)
class PauseCommitSettings:
    """Knobs of the pause-commit live mode; every value is clamped to a sane range, never fatal."""

    preview_interval: float = 1.0  # seconds between drafts
    min_pause_ms: int = 500
    min_segment_ms: int = 2000
    max_segment_ms: int = 8000
    min_range_db: float = 20.0

    @classmethod
    def from_env(cls) -> PauseCommitSettings:
        return cls(
            preview_interval=_env_float(
                "LIVE_ASR_PREVIEW_INTERVAL", cls.preview_interval, 0.2, 5.0
            ),
            min_pause_ms=_env_int("LIVE_ASR_MIN_PAUSE_MS", cls.min_pause_ms, 200, 2000),
            min_segment_ms=_env_int("LIVE_ASR_MIN_SEGMENT_MS", cls.min_segment_ms, 500, 5000),
            max_segment_ms=_env_int("LIVE_ASR_MAX_SEGMENT_MS", cls.max_segment_ms, 3000, 15000),
            min_range_db=_env_float("LIVE_ASR_MIN_RANGE_DB", cls.min_range_db, 6.0, 60.0),
        )

    def __post_init__(self) -> None:
        if self.max_segment_ms <= self.min_segment_ms:
            raise ValueError(
                f"max_segment_ms ({self.max_segment_ms}) must exceed min_segment_ms ({self.min_segment_ms})"
            )

    @property
    def pause_frames(self) -> int:
        return self.min_pause_ms // FRAME_MS

    @property
    def long_pause_frames(self) -> int:
        return 3 * self.pause_frames

    @property
    def min_segment_frames(self) -> int:
        return self.min_segment_ms // FRAME_MS

    @property
    def max_segment_frames(self) -> int:
        return self.max_segment_ms // FRAME_MS

    @property
    def search_frames(self) -> int:
        return min(SEARCH_MS // FRAME_MS, self.max_segment_frames)


CLOSE_GAP_FRAMES = CLOSE_GAP_MS // FRAME_MS
ISLAND_FRAMES = ISLAND_MS // FRAME_MS
SHORT_PAUSE_FRAMES = SHORT_PAUSE_MS // FRAME_MS
MIN_SPEECH_FRAMES = MIN_SPEECH_MS // FRAME_MS
MIN_PIECE_FRAMES = MIN_PIECE_MS // FRAME_MS
MIN_PREVIEW_FRAMES = MIN_PREVIEW_MS // FRAME_MS


def _wav_bytes(pcm16: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm16)
    return out.getvalue()


def _frame_db(pcm: bytes) -> np.ndarray:
    """dBFS of every complete 10 ms frame of ``pcm16`` (clamped at :data:`LEVEL_FLOOR_DB`)."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64) / 32768.0
    energy = np.square(samples.reshape(-1, FRAME_SAMPLES)).mean(axis=1)
    return np.maximum(10.0 * np.log10(energy + 1e-12), LEVEL_FLOOR_DB)


def _otsu(levels: np.ndarray) -> tuple[float, float, float]:
    """Otsu's split of a 1 dB histogram: ``(threshold, mean of the quiet class, mean of the loud)``.

    Unlike a fixed percentile this needs no given share of silence: with 600 ms pauses in a 16 s
    chunk only 7 % of the frames are quiet and the 10th percentile already lies inside speech.
    """
    if levels.size == 0:
        return LEVEL_FLOOR_DB, LEVEL_FLOOR_DB, LEVEL_FLOOR_DB
    low, high = float(levels.min()), float(levels.max())
    if high - low < 1.0:
        return low, low, high
    edges = np.arange(low, high + 1.0, 1.0)
    hist, edges = np.histogram(levels, bins=edges)
    centers = edges[:-1] + 0.5
    weight = hist.astype(np.float64)
    total = weight.sum()
    weight0 = np.cumsum(weight)
    weight1 = total - weight0
    sums = np.cumsum(weight * centers)
    valid = (weight0 > 0) & (weight1 > 0)
    mean0 = sums / np.maximum(weight0, 1e-9)
    mean1 = (sums[-1] - sums) / np.maximum(weight1, 1e-9)
    between = np.where(valid, weight0 * weight1 * (mean0 - mean1) ** 2, -1.0)
    best = int(np.argmax(between))
    return float(edges[best + 1]), float(mean0[best]), float(mean1[best])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` of every ``True`` run of a boolean array."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _close_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Fill non-speech runs shorter than ``max_gap_frames`` (dips inside words, plosives)."""
    out = mask.copy()
    for start, end in _runs(~mask):
        if 0 < start and end < len(mask) and end - start < max_gap_frames:
            out[start:end] = True
    return out


def _drop_islands(mask: np.ndarray, min_frames: int) -> np.ndarray:
    """Remove speech runs shorter than ``min_frames`` (clicks, single bursts)."""
    out = mask.copy()
    for start, end in _runs(mask):
        if end - start < min_frames:
            out[start:end] = False
    return out


def _speech_mask(levels: np.ndarray, threshold: float | None) -> np.ndarray:
    """Per-frame speech mask; ``None`` means no usable quiet/loud range, i.e. no pauses at all."""
    if threshold is None:
        return np.ones(len(levels), dtype=bool)
    return _drop_islands(_close_gaps(levels > threshold, CLOSE_GAP_FRAMES), ISLAND_FRAMES)


class _Source:
    def __init__(self, tag: int) -> None:
        self.tag = tag
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=MAX_QUEUED_PACKETS)
        self.task: asyncio.Task | None = None
        self.inflight: asyncio.Task | None = None  # the provider call in progress, if any
        self.next_seq = 0
        # Buffer since the last commit; ``frame_db``/``quiet`` are aligned with its frames.
        self.buf = bytearray()
        self.rest = bytearray()  # samples of an incomplete trailing frame
        self.frame_db = array("f")
        self.quiet = bytearray()
        self.levels: deque[float] = deque(maxlen=LEVEL_WINDOW_FRAMES)
        self.threshold: float | None = None  # level below which a frame is quiet
        self.quiet_run = 0
        self.pause_start: int | None = None  # frame index where the trailing pause began
        self.speech_frames = 0
        self.total_samples = 0  # accepted samples: the session-relative clock
        self.preview_n = -1  # ``n`` of the last draft word, covered by the next commit
        self.preview_text = ""
        self.next_preview_at = 0.0
        self.cooldown_until = 0.0


class PauseCommitSession:
    """One ``pcm_stream_v2`` session: same wire contract and lifecycle as the sidecar session."""

    def __init__(
        self,
        tags: list[int],
        transcribe: Callable[[bytes], Awaitable[str]],
        *,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        on_commit: Callable[[int, str, float, float, int], Any],
        on_failure: Callable[[str, str], Any] | None = None,
        max_total_bytes: int | None = None,
        settings: PauseCommitSettings | None = None,
    ) -> None:
        self._settings = settings or PauseCommitSettings.from_env()
        self._transcribe = transcribe
        self._send = send
        self._on_commit = on_commit
        self._on_failure = on_failure
        self._max_total_bytes = max_total_bytes
        self._sources = {tag: _Source(tag) for tag in tags}
        self._audio_bytes = 0
        self._closed = False
        self.flow = _RUNNING
        self.epoch = 0
        self._barriers: set[asyncio.Task] = set()
        self._latest: asyncio.Task | None = None
        self._flushing = False  # a barrier owns the buffers: the loops start no provider call
        self._reporting: asyncio.Task | None = None

    # ── lifecycle ──────────────────────────────────────────────────────────────

    @property
    def accepting_audio(self) -> bool:
        return not self._closed and self.flow == _RUNNING and not self._pending_barriers()

    def _pending_barriers(self) -> list[asyncio.Task]:
        return [task for task in self._barriers if not task.done()]

    async def start(self) -> None:
        for source in self._sources.values():
            source.task = asyncio.create_task(self._run(source), name=f"lh-pause-{source.tag}")

    async def aclose(
        self, pending: asyncio.CancelledError | None = None
    ) -> asyncio.CancelledError | None:
        """Stop every loop without flushing and without reporting a failure (a disconnect)."""
        self._closed = True
        self.flow = _FAILED
        barriers, self._barriers = self._barriers, set()
        self._latest = None
        current = asyncio.current_task()
        tasks = [s.task for s in self._sources.values() if s.task is not None] + list(barriers)
        calls = [s.inflight for s in self._sources.values() if s.inflight is not None]
        reporting, self._reporting = self._reporting, None
        for source in self._sources.values():
            source.task = None
        for task in tasks + calls:
            if task is not current:
                task.cancel("live pause session closed")
        for task in tasks + calls:
            if task is not current:
                pending = await reap(task, cancel=False, pending=pending)
        if reporting is not None and reporting is not current:
            # A failure's last word reaches the client before the channel is shut down. The report
            # is waited for directly, not through with_timeout: a host cancelling this close a
            # second time meanwhile gets its cancellation back as ``pending``, as from reap above.
            # Raised here, it would leave aclose() and skip the router's own channel shutdown.
            try:
                done, _ = await asyncio.wait({reporting}, timeout=REPORT_TIMEOUT_SECONDS)
            except asyncio.CancelledError as exc:
                pending = pending or exc
            else:
                if reporting not in done:
                    logger.warning(
                        "live pause failure report did not finish within %gs",
                        REPORT_TIMEOUT_SECONDS,
                    )
                if reporting.done() and not reporting.cancelled():
                    reporting.exception()  # retrieved: no "exception was never retrieved" later
        return pending

    # ── audio in ───────────────────────────────────────────────────────────────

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
            raise StreamProtocolError(
                "audio_gap", "audio received after a pause/stop barrier until resume ack"
            )
        if tag not in self._sources:
            raise StreamProtocolError(
                "audio_gap", f"audio source tag {tag} is not configured for this session"
            )
        if len(audio) > SEQ_BYTES + MAX_PACKET_BYTES:
            raise StreamProtocolError(
                "audio_gap",
                f"source {tag}: audio frame exceeds {SEQ_BYTES + MAX_PACKET_BYTES} bytes",
            )
        if len(audio) < SEQ_BYTES:
            raise StreamProtocolError("audio_gap", "audio frame too short for a sequence number")
        self._audio_bytes += len(audio)
        if self._max_total_bytes is not None and self._audio_bytes > self._max_total_bytes:
            raise StreamProtocolError(
                "overflow",
                f"source {tag}: cumulative audio cap of {self._max_total_bytes} bytes exceeded",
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

    # ── the per-source loop ────────────────────────────────────────────────────

    async def _run(self, source: _Source) -> None:
        """Take packets as fast as they arrive: nothing here waits on the ASR provider."""
        loop = asyncio.get_running_loop()
        source.next_preview_at = loop.time() + self._settings.preview_interval
        try:
            while True:
                pcm = None
                wait = source.next_preview_at - loop.time()
                if wait > 0:
                    try:
                        pcm = await asyncio.wait_for(source.queue.get(), wait)
                    except asyncio.TimeoutError:  # not the builtin TimeoutError before 3.11
                        pass
                else:
                    try:
                        pcm = source.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                if pcm is not None:
                    try:
                        self._feed(source, pcm)
                    finally:
                        # Fed, not decoded: a barrier's join() must not wait for a provider call.
                        source.queue.task_done()
                    self._start_commit(source)
                now = loop.time()
                if now >= source.next_preview_at:
                    source.next_preview_at = now + self._settings.preview_interval
                    self._start_preview(source)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a dead loop must end the session, not hang it
            logger.exception("live pause session source %s loop failed", source.tag)
            self._fail("provider_error", f"source {source.tag}: session loop failed")

    def _spawn(self, source: _Source, call: Awaitable[object], what: str) -> None:
        """Run one provider call of a source outside its loop, one call per source at a time."""
        source.inflight = asyncio.create_task(
            self._own(source, call, what), name=f"lh-pause-{what}"
        )

    async def _own(self, source: _Source, call: Awaitable[object], what: str) -> None:
        try:
            await call
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a fault inside a call ends the session, never the loop
            logger.exception("live pause %s of source %s failed", what, source.tag)
            self._fail("provider_error", f"source {source.tag}: {what} failed")
        finally:
            source.inflight = None

    def _start_commit(self, source: _Source) -> None:
        """Plan the next commit after a packet; nothing is re-planned until a packet arrives
        after the call it started is over."""
        if source.inflight is None and not self._flushing:
            cut = self._plan_cut(source)
            if cut is not None:
                self._spawn(source, self._commit(source, cut), "commit")

    def _threshold(self, source: _Source) -> float | None:
        """Level below which a frame counts as quiet; ``None`` while no pause can be told at all."""
        if len(source.levels) < LEVEL_WARMUP_FRAMES:
            return None
        levels = np.asarray(source.levels, dtype=np.float32)
        split, quiet_mean, loud_mean = _otsu(levels)
        if loud_mean - quiet_mean < self._settings.min_range_db:
            # one class only (constant noise, a single utterance without pauses): nothing to cut at
            if float(np.percentile(levels, 90)) < SILENCE_CEILING_DB:
                return SILENCE_CEILING_DB  # ... and no signal at all: every frame is quiet
            return None
        floor = (
            float(np.percentile(levels, 10))
            if float((levels <= split).mean()) >= 0.10
            else float(quiet_mean)
        )
        ceiling = float(np.percentile(levels, 90))
        return floor + THRESHOLD_FRACTION * (ceiling - floor)

    def _feed(self, source: _Source, pcm: bytes) -> None:
        data = bytes(source.rest) + pcm
        count = len(data) // FRAME_BYTES
        source.rest = bytearray(data[count * FRAME_BYTES :])
        source.total_samples += len(pcm) // 2
        if not count:
            return
        db = _frame_db(data[: count * FRAME_BYTES])
        source.levels.extend(float(value) for value in db)
        source.buf += data[: count * FRAME_BYTES]
        source.frame_db.extend(float(value) for value in db)
        source.threshold = self._threshold(source)
        # The whole buffer is re-marked with what is known now: a threshold learned later, a gap
        # closed once both of its sides arrived. The audio itself is never touched.
        quiet = ~_speech_mask(np.asarray(source.frame_db, dtype=np.float32), source.threshold)
        source.quiet = bytearray(quiet.astype(np.uint8).tobytes())
        self._sync_state(source)

    def _plan_cut(self, source: _Source) -> int | None:
        """Frame index of the next commit, ``-1`` to drop the buffer, ``None`` to keep listening."""
        settings = self._settings
        frames = len(source.frame_db)
        if frames >= settings.max_segment_frames:
            # Forced cuts are level-made, so a buffer that holds almost no speech is let go rather
            # than decoded: a click between pauses is not a phrase, and a pause of ``long_pause_ms``
            # has already committed every short utterance on its own.
            if source.speech_frames < MIN_SPEECH_FRAMES:
                return -1
            return self._cap_cut(source)
        if source.speech_frames == 0 or source.pause_start is None:
            return None
        cut = source.pause_start + settings.pause_frames // 2
        if source.quiet_run >= settings.long_pause_frames:
            return cut  # the speaker stopped: commit what was said, short or not
        if (
            source.quiet_run >= settings.pause_frames
            and source.pause_start >= settings.min_segment_frames
        ):
            return cut
        return None

    def _cap_cut(self, source: _Source) -> int:
        """No pause was committed before the cap: the middle of a pause that runs into it, else
        the quietest frame of the last ``SEARCH_MS`` (never before ``min_segment_ms``)."""
        settings = self._settings
        frames = len(source.frame_db)
        window_start = frames - settings.search_frames
        if (
            source.quiet_run >= SHORT_PAUSE_FRAMES
            and source.pause_start is not None
            and source.pause_start >= window_start
        ):
            return source.pause_start + (frames - source.pause_start) // 2
        low = max(settings.min_segment_frames, window_start)
        return low + int(np.argmin(np.asarray(source.frame_db[low:frames], dtype=np.float32)))

    def _sync_state(self, source: _Source) -> None:
        """Speech count and the trailing pause (its length and where it began) from the flags."""
        source.speech_frames = len(source.quiet) - sum(source.quiet)
        source.quiet_run = 0
        for flag in reversed(source.quiet):
            if not flag:
                break
            source.quiet_run += 1
        source.pause_start = len(source.quiet) - source.quiet_run if source.quiet_run else None

    def _reset(self, source: _Source) -> None:
        source.buf.clear()
        source.frame_db = array("f")
        source.quiet.clear()
        source.quiet_run = 0
        source.pause_start = None
        source.speech_frames = 0
        # ``preview_n`` keeps growing: word numbers stay unique for the whole session, which is
        # what the client's committed floor (``n > covered_word_n``) relies on.
        source.preview_text = ""

    def _buffer_start(self, source: _Source) -> float:
        return (source.total_samples - len(source.buf) // 2 - len(source.rest) // 2) / SAMPLE_RATE

    async def _decode(self, pcm: bytes) -> str:
        text = await asyncio.wait_for(self._transcribe(_wav_bytes(pcm)), DECODE_TIMEOUT_SECONDS)
        return (text or "").strip()

    def _empty_draft(self, source: _Source) -> dict[str, Any]:
        return PreviewMessage(
            source=source.tag, epoch=self.epoch, replace=True, words=[]
        ).model_dump()

    async def _drop(self, source: _Source) -> None:
        """Let the whole buffer go undecoded and withdraw its draft, if one is shown."""
        shown = bool(source.preview_text) and not self._closed
        self._reset(source)  # before the await: packets fed meanwhile are kept
        if shown:
            await self._send(self._empty_draft(source))

    async def _commit(self, source: _Source, cut: int, *, patient: bool = False) -> bool:
        """Decode ``[0, cut)`` as one piece and hand it to ``on_commit``; ``False`` keeps the buffer.

        A commit the loop plans waits out the cooldown after a failed decode; the flush of a
        ``pause``/``stop`` barrier (``patient``) tries once more, whatever happened before.
        """
        if cut < 0:
            await self._drop(source)
            return True
        frames = len(source.frame_db)
        start = self._buffer_start(source)
        end = start + cut * FRAME_SAMPLES / SAMPLE_RATE
        loop = asyncio.get_running_loop()
        if cut >= MIN_PIECE_FRAMES and not patient and loop.time() < source.cooldown_until:
            # The provider just failed: do not hammer it ...
            if frames >= 3 * self._settings.max_segment_frames:
                # ... but never hold audio unbounded.
                logger.error(
                    "live pause buffer of source %s holds %d frames after failures; dropped",
                    source.tag,
                    frames,
                )
                await self._drop(source)
            return False
        text = ""
        if cut >= MIN_PIECE_FRAMES:
            try:
                text = await self._decode(bytes(source.buf[: cut * FRAME_BYTES]))
            except Exception:  # noqa: BLE001 - provider down or slow: keep the audio for the next
                logger.warning(
                    "live pause commit decode failed; audio kept for the next commit", exc_info=True
                )
                source.cooldown_until = loop.time() + RETRY_COOLDOWN_SECONDS
                return False
            if self._closed:  # the session ended while the provider was thinking
                return False
        # The loop kept feeding during the decode; nothing above ``cut`` was touched by that.
        del source.buf[: cut * FRAME_BYTES]
        del source.frame_db[:cut]
        del source.quiet[:cut]
        self._sync_state(source)
        # ``preview_n`` only ever grows, so draft numbers stay above every committed floor; the
        # client is told which drafts a commit covers only while one is actually shown.
        covered, source.preview_text = (source.preview_n if source.preview_text else -1), ""
        if text:
            result = self._on_commit(source.tag, text, start, end, covered)
            if asyncio.iscoroutine(result):
                await result
        elif covered >= 0:
            await self._send(self._empty_draft(source))
        return True

    def _start_preview(self, source: _Source) -> None:
        """Due: re-read the whole buffer as one draft; the client replaces its previous draft."""
        if source.inflight is not None or self._flushing or self._closed or self.flow != _RUNNING:
            return
        if (
            asyncio.get_running_loop().time() < source.cooldown_until
            or len(source.frame_db) < MIN_PREVIEW_FRAMES
            or source.speech_frames == 0
        ):
            return
        self._spawn(source, self._finish_preview(source, bytes(source.buf)), "preview")

    async def _finish_preview(self, source: _Source, pcm: bytes) -> None:
        try:
            text = await self._decode(pcm)
        except Exception:  # noqa: BLE001 - a draft is optional; the commit retries
            logger.debug("live pause preview decode failed", exc_info=True)
            return
        if self._closed or self.flow != _RUNNING or self._flushing or not text:
            return  # a barrier took over while the provider was thinking: it commits instead
        if text == source.preview_text:
            return  # unchanged audio: no repeated draft
        source.preview_n += 1
        source.preview_text = text
        start = self._buffer_start(source)
        end = min(start + len(pcm) / 2 / SAMPLE_RATE, source.total_samples / SAMPLE_RATE)
        await self._send(
            PreviewMessage(
                source=source.tag,
                epoch=self.epoch,
                replace=True,
                words=[SourceWord(n=source.preview_n, text=text, start=start, end=end)],
            ).model_dump()
        )

    # ── barriers ───────────────────────────────────────────────────────────────

    def submit(self, kind: str) -> None:
        """Queue ``pause``/``stop``/``resume`` behind any barrier already queued."""
        if self._closed or self.flow == _FAILED or kind not in ("pause", "stop", "resume"):
            return
        if self.flow == _STOPPED and kind != "stop":
            return
        previous, self._latest = self._latest, None
        barrier = asyncio.create_task(self._chain(previous, kind), name=f"lh-pause-{kind}")
        self._latest = barrier
        self._barriers.add(barrier)
        barrier.add_done_callback(self._barriers.discard)

    async def _chain(self, previous: asyncio.Task | None, kind: str) -> None:
        if previous is not None and (pending := await reap(previous, cancel=False)) is not None:
            raise pending
        if self._closed or self.flow == _FAILED:
            return
        try:
            await with_timeout(self._run_barrier(kind), BARRIER_TIMEOUT_SECONDS)
        except TimeoutError:
            self._fail(
                "provider_error", f"{kind} barrier timed out after {BARRIER_TIMEOUT_SECONDS}s"
            )
        except Exception as exc:  # noqa: BLE001 - any fault inside a barrier is terminal
            self._fail("provider_error", f"{kind} barrier failed: {type(exc).__name__}: {exc}")

    async def _run_barrier(self, kind: str) -> None:
        if self.flow == _STOPPED and kind != "stop":
            return
        if kind == "resume":
            if self.flow != _PAUSED:
                return
            self.epoch += 1
            for source in self._sources.values():
                source.next_seq = 0
                source.next_preview_at = 0.0
            self.flow = _RUNNING
            await self._send(ControlAckMessage(type="resumed", epoch=self.epoch).model_dump())
            return
        if self.flow == (_PAUSED if kind == "pause" else _STOPPED):
            return
        # ``stop`` from PAUSED still commits what an earlier flush could not (the sidecar session's
        # commit_pending() is unconditional too). While the flag is set the loops keep taking
        # packets but start no provider call, so the flush owns every buffer.
        self._flushing = True
        try:
            for source in self._sources.values():
                await source.queue.join()  # every accepted packet is in its buffer
                await self._settle(source)  # ... and the provider call it started has returned
            await self._flush()
        finally:
            self._flushing = False
        if kind == "stop":
            for source in self._sources.values():
                if source.speech_frames:
                    logger.warning(
                        "live pause stop leaves %.1f s of source %s undecoded",
                        source.speech_frames * FRAME_MS / 1000,
                        source.tag,
                    )
        self.flow = _PAUSED if kind == "pause" else _STOPPED
        ack = "paused" if kind == "pause" else "stopped"
        await self._send(ControlAckMessage(type=ack, epoch=self.epoch).model_dump())

    async def _settle(self, source: _Source) -> None:
        """Wait for the provider call a source has in flight: nothing may commit under it."""
        call = source.inflight
        if call is not None:
            await asyncio.wait({call})  # the call's own cancellation is not this barrier's

    async def _flush(self) -> None:
        """Commit what every source still holds; a failed decode keeps the audio for after the resume."""
        for source in self._sources.values():
            frames = len(source.frame_db)
            if frames < MIN_PIECE_FRAMES or source.speech_frames == 0:
                await self._drop(source)
                continue
            cut = (
                frames
                if source.pause_start is None
                else min(frames, source.pause_start + self._settings.pause_frames // 2)
            )
            await self._commit(source, cut, patient=True)

    # ── failure ────────────────────────────────────────────────────────────────

    def _fail(self, code: str, message: str) -> None:
        if self._closed or self.flow == _FAILED:
            return
        self._closed = True
        self.flow = _FAILED
        current = asyncio.current_task()
        for source in self._sources.values():
            if source.task is not None and source.task is not current:
                source.task.cancel()
        for barrier in list(self._barriers):
            if barrier is not current:
                barrier.cancel()
        self._reporting = asyncio.create_task(self._report(code, message), name="lh-pause-failure")

    async def _report(self, code: str, message: str) -> None:
        if self._on_failure is None:
            return
        try:
            result = self._on_failure(code, message)
            if asyncio.iscoroutine(result):
                await result
        except Exception:  # noqa: BLE001 - reporting must never raise into the loop
            logger.exception("live pause failure report failed")
