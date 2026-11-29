"""Framework-light stream session logic for the live ASR sidecar.

Nothing here imports asyncio, HTTP, torch or gigaam: the :class:`StreamSession`
runs on the single inference worker thread and only turns PCM bytes and native
words into wire dicts. Audio and recognised text are returned to the caller and
never logged.
"""

from __future__ import annotations

import array
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

SAMPLE_RATE = 16_000
GRID = 160  # 10 ms RMS grid, in accepted samples
WINDOW = 4_800  # trailing RMS window, 300 ms
WINDOW_CELLS = WINDOW // GRID
QUIET_TICKS = 200  # 2 s of consecutive quiet grid ticks
QUIET_MEAN_SQUARE = 1e-5  # 10 ** (-50 / 10): -50 dBFS
HARD_LIMIT = 120 * SAMPLE_RATE  # 1,920,000 accepted samples per decoder epoch
MIN_FRAME_BYTES = 2
MAX_FRAME_BYTES = 3200  # 100 ms of PCM16LE mono 16 kHz


def is_audio_frame(pcm: bytes) -> bool:
    """Even length, 2..3200 bytes."""
    return MIN_FRAME_BYTES <= len(pcm) <= MAX_FRAME_BYTES and len(pcm) % 2 == 0


@dataclass(frozen=True)
class NativeWord:
    """One word emitted by the native recognizer, relative to its decoder start."""

    text: str
    start: float
    end: float


class Recognizer(Protocol):
    """Per-connection native recognizer; every method runs on the worker thread."""

    def feed(self, pcm: bytes) -> list[NativeWord]: ...

    def flush(self) -> list[NativeWord]: ...

    def reset(self) -> None: ...


class StreamSession:
    """One source stream: accepts PCM frames, returns wire word dicts.

    Decoder epochs are bounded by a flush at 2 s of trailing silence once a word
    exists, or a hard cap of 120 s of accepted audio. A reset is invisible on the
    wire except through the continuing ``n`` counter and the absolute times.
    """

    def __init__(self, native: Recognizer) -> None:
        self.native = native
        self.accepted = 0  # samples accepted since open
        self.words = 0  # per-connection monotonic word counter
        self.base = 0  # accepted samples at the start of the current epoch
        self.fed = 0  # samples fed to the current epoch
        self.seen = False  # a word was emitted in the current epoch
        self._cells: deque[int] = deque()  # sum of squares per complete grid cell
        self._window_sum = 0  # running sum of the cells in the trailing window
        self._cell_sum = 0  # sum of squares of the partial grid cell
        self._cell_len = 0
        self._quiet_run = 0  # consecutive quiet grid ticks
        self._last_loud = 0  # most recent non-quiet grid edge (0 initially)
        self._ticks = 0  # grid edges evaluated so far

    # -- public API -------------------------------------------------------

    def feed(self, pcm: bytes) -> list[dict[str, Any]]:
        """Feed one validated PCM16LE frame; returns newly emitted wire words."""
        if not is_audio_frame(pcm):
            raise ValueError("invalid PCM frame")
        out: list[dict[str, Any]] = []
        view = memoryview(pcm)
        pos = 0
        while pos < len(view):
            take = self._take((len(view) - pos) // 2)
            part = bytes(view[pos : pos + 2 * take])
            pos += 2 * take
            self._accept(part)
            self.fed += take
            out.extend(self._publish(self.native.feed(part)))
            if self._reset_due():
                self._end_epoch(out)
        return out

    def flush(self) -> list[dict[str, Any]]:
        """Drain the recognizer; a never-fed recognizer is not flushed natively."""
        if self.fed == 0:
            return []
        return self._publish(self.native.flush())

    # -- packet splitting ---------------------------------------------------

    def _take(self, remaining: int) -> int:
        """Samples that may be fed in one native call before a reset point."""
        limit = min(self.base + HARD_LIMIT, self.accepted + remaining)
        if self.seen:
            # Quiet resets need QUIET_TICKS consecutive quiet ticks after the
            # last loud edge; feed in one call up to that earliest edge, then
            # step grid edge by grid edge so the split is exact.
            safe = self._last_loud + QUIET_TICKS * GRID
            if self.accepted < safe:
                return min(limit, safe) - self.accepted
            edge = (self.accepted // GRID + 1) * GRID
            return min(limit, edge) - self.accepted
        return limit - self.accepted

    def _accept(self, part: bytes) -> None:
        values = array.array("h")
        values.frombytes(part)
        if sys.byteorder == "big":
            values.byteswap()
        self.accepted += len(values)
        pos = 0
        while pos < len(values):
            need = GRID - self._cell_len
            cell = values[pos : pos + need]
            pos += len(cell)
            self._cell_sum += sum(v * v for v in cell)
            self._cell_len += len(cell)
            if self._cell_len == GRID:
                self._tick(self._cell_sum)
                self._cell_sum = 0
                self._cell_len = 0

    def _tick(self, cell_sum: int) -> None:
        self._ticks += 1
        self._cells.append(cell_sum)
        self._window_sum += cell_sum
        if len(self._cells) > WINDOW_CELLS:
            self._window_sum -= self._cells.popleft()
        count = len(self._cells) * GRID
        # mean(x^2) / 32768^2 < 1e-5, in exact integer arithmetic.
        quiet = self._window_sum * 100_000 < count * 1_073_741_824
        if quiet:
            self._quiet_run += 1
        else:
            self._quiet_run = 0
            self._last_loud = self._ticks * GRID

    # -- epochs -------------------------------------------------------------

    def _reset_due(self) -> bool:
        age = self.accepted - self.base
        if age >= HARD_LIMIT:
            return True
        return self.seen and self._quiet_run >= QUIET_TICKS and age >= QUIET_TICKS * GRID

    def _end_epoch(self, out: list[dict[str, Any]]) -> None:
        if self.fed > 0:
            out.extend(self._publish(self.native.flush()))
        self.native.reset()
        self.base = self.accepted
        self.fed = 0
        self.seen = False

    def _publish(self, words: list[NativeWord]) -> list[dict[str, Any]]:
        cap = self.accepted / SAMPLE_RATE
        offset = self.base / SAMPLE_RATE
        out: list[dict[str, Any]] = []
        for word in words:
            start = max(offset + word.start, 0.0)
            # Model word end may overshoot accepted samples by float rounding.
            end = min(max(offset + word.end, start), cap)
            start = min(start, end)
            out.append({"n": self.words, "text": word.text, "start": start, "end": end})
            self.words += 1
            self.seen = True
        return out


class Job:
    __slots__ = ("work", "cancelled", "result", "error")

    def __init__(self, work: Callable[[], Any]) -> None:
        self.work = work
        self.cancelled = False
        self.result: Any = None
        self.error: BaseException | None = None


class InferenceWorker:
    """Single thread that executes every native/torch call in FIFO order.

    Each stream hands over at most one job at a time (it awaits the result
    before reading another frame), so a FIFO queue alternates fairly between
    the active streams. ``current``/``since`` describe the job being executed
    so an independent watchdog can time it.
    """

    def __init__(
        self,
        *,
        on_finished: Callable[[Job], None] | None = None,
        name: str = "live-asr-worker",
    ) -> None:
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._lock = threading.Lock()
        self._current: Job | None = None
        self._since: float | None = None
        self._on_finished = on_finished
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._queue.put(None)
        self._thread.join(timeout)

    def snapshot(self) -> tuple[Job | None, float | None]:
        """The job being executed and the monotonic time it started."""
        with self._lock:
            return self._current, self._since

    def submit(self, work: Callable[[], Any]) -> Job:
        job = Job(work)
        self._queue.put(job)
        return job

    @staticmethod
    def cancel(job: Job) -> None:
        job.cancelled = True

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            if job.cancelled:
                continue
            with self._lock:
                self._current = job
                self._since = time.monotonic()
            try:
                job.result = job.work()
            except BaseException as exc:  # surfaced to the stream as provider_error
                job.error = exc
            finally:
                with self._lock:
                    self._current = None
                    self._since = None
            if self._on_finished is not None:
                self._on_finished(job)
