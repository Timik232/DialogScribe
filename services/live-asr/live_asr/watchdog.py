"""Independent watchdog for the single inference worker.

It runs on its own thread and never touches the event loop: it times the job the
worker is executing and, once ``inference_timeout`` has passed, reports the stall
(to fail the affected streams and refuse new work) and, if the worker has still
not returned after a further ``watchdog_grace``, exits the process non-zero so
the supervisor restarts it. Each action fires at most once per job.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable

EXIT_CODE = 70  # EX_SOFTWARE


def exit_process(code: int) -> None:
    """Default exit callable: immediate, cannot be blocked by the stuck worker."""
    try:
        sys.stderr.write(f"live-asr: inference worker stuck, exiting with {code}\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - nothing may stop the exit
        pass
    os._exit(code)


class Watchdog:
    def __init__(
        self,
        worker,
        *,
        inference_timeout: float,
        watchdog_grace: float,
        on_stall: Callable[[object], None],
        exit_process: Callable[[int], None] = exit_process,
        exempt: Callable[[object], bool] | None = None,
        name: str = "live-asr-watchdog",
    ) -> None:
        self._worker = worker
        self._inference_timeout = inference_timeout
        self._watchdog_grace = watchdog_grace
        self._on_stall = on_stall
        self._exit_process = exit_process
        self._exempt = exempt
        self._stop = threading.Event()
        self._stalled_for = None
        self._exited_for = None
        self._interval = max(0.005, min(0.25, (inference_timeout + watchdog_grace) / 20))
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.check()

    def check(self) -> None:
        """Evaluate the worker once (also used directly by tests)."""
        job, since = self._worker.snapshot()
        if job is None or since is None or (self._exempt is not None and self._exempt(job)):
            return
        elapsed = time.monotonic() - since
        if elapsed >= self._inference_timeout + self._watchdog_grace:
            if self._exited_for is not job:
                self._exited_for = job
                self._exit_process(EXIT_CODE)
        elif elapsed >= self._inference_timeout and self._stalled_for is not job:
            self._stalled_for = job
            self._on_stall(job)
