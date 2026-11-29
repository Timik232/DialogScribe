"""WebSocket sidecar app: one native ASR model, one inference worker, two streams.

Wire contract (``/internal/v1/stream``): binary frames are raw PCM16LE mono
16 kHz (even, 2..3200 bytes); text frames are only ``{"type":"flush"}``. The
server answers ``ready``/``refused`` on open, ``delta`` word lists, ``done`` after
a flush and ``error`` + close 4413 on failure. Nothing about audio or recognised
text is ever logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from starlette.websockets import WebSocketDisconnect, WebSocketState

from .core import InferenceWorker, Job, Recognizer, StreamSession, is_audio_frame
from .watchdog import Watchdog, exit_process

log = logging.getLogger("live_asr")

STREAM_PATH = "/internal/v1/stream"
MAX_STREAMS = 2
SHUTDOWN_GRACE = 5
CLOSE_REFUSED = 4429
CLOSE_ERROR = 4413
CLOSE_DONE = 1000
CLOSE_ABORT = 1012

RecognizerFactory = Callable[[], Recognizer]
Loader = Callable[[], RecognizerFactory]


def _is_control(text: Any, kind: str) -> bool:
    try:
        frame = json.loads(text)
    except (TypeError, ValueError):
        return False
    return isinstance(frame, dict) and frame.get("type") == kind


def is_flush(text: Any) -> bool:
    return _is_control(text, "flush")


def is_ping(text: Any) -> bool:
    return _is_control(text, "ping")


class StreamError(Exception):
    """A stream failed with a wire error code."""


class AbortError(Exception):
    """The server is shutting down."""


class _Stream:
    __slots__ = ("stream_id", "failed", "wake", "waiter", "last_bytes")

    def __init__(self, stream_id: str) -> None:
        self.stream_id = stream_id
        self.failed: str | None = None
        self.wake = asyncio.get_running_loop().create_future()
        self.waiter: asyncio.Future | None = None
        self.last_bytes = asyncio.get_running_loop().time()

    def interrupt(self, error: BaseException) -> None:
        """Wake the handler wherever it waits (receive or worker job)."""
        if self.waiter is not None and not self.waiter.done():
            self.waiter.set_exception(error)
        if not self.wake.done():
            self.wake.set_result(None)


class LiveServer:
    """Loop-owned state: readiness, leases and the bridge to the worker thread."""

    def __init__(
        self,
        loader: Loader,
        *,
        idle_timeout: float,
        inference_timeout: float,
        watchdog_grace: float,
        exit_process: Callable[[int], None],
        max_streams: int = MAX_STREAMS,
    ) -> None:
        self.loader = loader
        self.idle_timeout = idle_timeout
        self.max_streams = max_streams
        self.exit_process = exit_process
        self.factory: RecognizerFactory | None = None
        self.warm = False
        self.warm_job: Job | None = None
        self.exiting = False
        self.stalled: Job | None = None
        self.streams: dict[str, _Stream] = {}
        self.pending: set[Job] = set()
        self.waiters: dict[Job, asyncio.Future] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.worker = InferenceWorker(on_finished=self._finished_thread)
        self.watchdog = Watchdog(
            self.worker,
            inference_timeout=inference_timeout,
            watchdog_grace=watchdog_grace,
            on_stall=self._stall_thread,
            exit_process=exit_process,
            exempt=lambda job: job is self.warm_job,
        )

    @property
    def ready(self) -> bool:
        return self.warm and self.stalled is None and not self.exiting

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.worker.start()
        self.watchdog.start()
        self.warm_job = self.worker.submit(self._load)

    def _load(self) -> RecognizerFactory:
        # Runs on the worker thread: every torch call stays off the event loop.
        self.factory = self.loader()
        return self.factory

    async def stop(self) -> None:
        self.exiting = True
        self.watchdog.stop()
        for stream in list(self.streams.values()):
            stream.interrupt(AbortError())
        await asyncio.to_thread(self.worker.stop, 2.0)

    # -- worker bridge (worker thread -> loop) ------------------------------

    def _post(self, callback: Callable[..., None], *args: Any) -> None:
        try:
            self.loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:  # loop already closed during shutdown
            pass

    def _finished_thread(self, job: Job) -> None:
        self._post(self._finished, job)

    def _stall_thread(self, job: Job) -> None:
        self._post(self._declare_stall, job)

    def _finished(self, job: Job) -> None:
        if job is self.warm_job:
            if job.error is not None:
                # Warm-up failed: a cold sidecar never becomes ready, exit non-zero.
                log.error("model load failed: %s", type(job.error).__name__)
                self.exiting = True
                self.exit_process(78)
            else:
                self.warm = True
                log.info("model warm")
            return
        fut = self.waiters.pop(job, None)
        if fut is not None and not fut.done():
            fut.set_result(None)
        if job is self.stalled:
            # The worker returned: late output is dropped, fresh work is accepted.
            self.stalled = None
            log.info("inference worker returned after stall")

    def _declare_stall(self, job: Job) -> None:
        if self.exiting or self.stalled is not None or self.worker.snapshot()[0] is not job:
            return
        self.stalled = job
        for pending in self.pending:
            InferenceWorker.cancel(pending)
        self.pending.clear()
        log.error("inference timeout: failing %d stream(s)", len(self.streams))
        for stream in list(self.streams.values()):
            stream.failed = "inference_timeout"
            self.release(stream)
            stream.interrupt(StreamError("inference_timeout"))

    async def run(self, work: Callable[[], Any], stream: _Stream) -> Any:
        """Execute ``work`` on the worker thread and wait for its result."""
        if self.stalled is not None or self.exiting:
            raise AbortError()
        job = self.worker.submit(work)
        fut = self.loop.create_future()
        self.waiters[job] = fut
        self.pending.add(job)
        stream.waiter = fut
        try:
            await fut
        finally:
            stream.waiter = None
            self.waiters.pop(job, None)
            self.pending.discard(job)
        if job.error is not None:
            raise StreamError("provider_error")
        return job.result

    # -- streams ------------------------------------------------------------

    def release(self, stream: _Stream) -> None:
        self.streams.pop(stream.stream_id, None)

    async def open_stream(self, ws: WebSocket) -> None:
        await ws.accept()
        # Let disconnects already in flight release their lease before judging.
        await asyncio.sleep(0)
        if not self.ready or len(self.streams) >= self.max_streams:
            await ws.send_json({"type": "refused", "reason": "capacity"})
            await ws.close(CLOSE_REFUSED)
            return
        stream = _Stream(uuid.uuid4().hex)
        self.streams[stream.stream_id] = stream
        try:
            session = StreamSession(await self.run(self.factory, stream))
            await ws.send_json({"type": "ready", "stream_id": stream.stream_id})
            await self._serve(ws, stream, session)
        except AbortError:
            self.release(stream)
            if ws.application_state == WebSocketState.CONNECTED:
                await ws.close(CLOSE_ABORT)
        except WebSocketDisconnect:
            pass
        except StreamError as exc:
            self.release(stream)
            await self._fail(ws, str(exc))
        except Exception as exc:  # any upstream exception: content is never logged
            log.error("stream error: %s", type(exc).__name__)
            self.release(stream)
            await self._fail(ws, "provider_error")
        finally:
            self.release(stream)

    async def _serve(self, ws: WebSocket, stream: _Stream, session: StreamSession) -> None:
        while True:
            recv = asyncio.create_task(ws.receive())
            remaining = self.idle_timeout - (self.loop.time() - stream.last_bytes)
            await asyncio.wait(
                {recv, stream.wake}, timeout=max(remaining, 0.0), return_when=asyncio.FIRST_COMPLETED
            )
            if recv.done() and stream.failed is None:
                message = recv.result()
            else:
                # Idle, failed or shutdown: the abandoned receive is discarded.
                recv.cancel()
                await asyncio.gather(recv, return_exceptions=True)
                if stream.wake.done():
                    if stream.failed is not None:
                        raise StreamError(stream.failed) from None
                    raise AbortError()
                raise StreamError("idle") from None
            if message["type"] == "websocket.disconnect":
                return
            if "bytes" in message:
                pcm = message["bytes"]
                if not is_audio_frame(pcm):
                    raise StreamError("bad_frame")
                stream.last_bytes = self.loop.time()
                words = await self.run(
                    lambda pcm=pcm: session.feed(pcm), stream
                )
                if words:
                    await ws.send_json({"type": "delta", "words": words})
                continue
            if is_ping(message.get("text")):
                stream.last_bytes = self.loop.time()
                continue
            if not is_flush(message.get("text")):
                raise StreamError("bad_frame")
            # Audio before the flush was already processed frame by frame.
            words = await self.run(session.flush, stream)
            if words:
                await ws.send_json({"type": "delta", "words": words})
            await ws.send_json(
                {"type": "done", "samples": session.accepted, "words": session.words}
            )
            self.release(stream)
            await ws.close(CLOSE_DONE)
            return

    async def _fail(self, ws: WebSocket, code: str) -> None:
        if ws.application_state != WebSocketState.CONNECTED:
            return
        try:
            await ws.send_json({"type": "error", "code": code})
            await ws.close(CLOSE_ERROR)
        except Exception:  # noqa: BLE001 - the peer may already be gone
            pass


def create_app(
    loader: Loader,
    *,
    idle_timeout: float = 120.0,
    inference_timeout: float = 5.0,
    watchdog_grace: float = 5.0,
    exit_process: Callable[[int], None] = exit_process,
    max_streams: int = MAX_STREAMS,
) -> FastAPI:
    """``loader`` warms the model on the worker thread and returns the factory
    that builds one recognizer per connection."""
    server = LiveServer(
        loader,
        idle_timeout=idle_timeout,
        inference_timeout=inference_timeout,
        watchdog_grace=watchdog_grace,
        exit_process=exit_process,
        max_streams=max_streams,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        server.start()
        try:
            yield
        finally:
            await server.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        if server.ready:
            return JSONResponse({"ready": True})
        return JSONResponse({"ready": False}, status_code=503)

    @app.websocket(STREAM_PATH)
    async def stream(ws: WebSocket) -> None:
        await server.open_stream(ws)

    return app


def main() -> None:
    """Uvicorn entrypoint: ``python -m live_asr.asgi``."""
    import uvicorn

    from .factory import load_factory

    logging.basicConfig(
        level=os.environ.get("LIVE_ASR_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(
        create_app(load_factory),
        host=os.environ.get("LIVE_ASR_HOST", "0.0.0.0"),
        port=int(os.environ.get("LIVE_ASR_PORT", "8080")),
        access_log=False,
        timeout_graceful_shutdown=SHUTDOWN_GRACE,
    )


if __name__ == "__main__":
    main()
