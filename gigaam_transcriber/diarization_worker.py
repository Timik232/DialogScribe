"""Private single-job GPU service. No network listener, database or ASR credentials."""
from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import socketserver
import stat
import tempfile
import wave
from contextlib import contextmanager
from pathlib import Path

from .diarization_rpc import COUNTS, MAX_AUDIO, frame, intervals, receive

log = logging.getLogger(__name__)


@contextmanager
def stop_on_term():
    """Unwind the listener and reap the CUDA child on container stop."""
    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(0)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _serve_model(pipe, infer):
    if infer is None:
        from .transcriber import GigaAMTranscriber

        infer = GigaAMTranscriber()._get_speaker_segments
    with pipe:
        while True:
            pipe.send("ready")
            try:
                path, options = pipe.recv()
            except EOFError:
                return
            try:
                turns = infer(path, **options)
            except Exception as exc:
                log.warning("Model failed: %s", type(exc).__name__)
                turns = None
            pipe.send(turns)


class Inference:
    """Keep CUDA warm in a replaceable child; the listener owns the temporary WAV."""

    def __init__(self, infer=None, *, timeout=900, context=None):
        self.context = context or multiprocessing.get_context("spawn")
        self.infer = infer
        self.timeout = timeout
        self.child = None

    def _stop(self):
        if self.child is not None:
            self.pipe.close()
            if self.child.is_alive():
                self.child.kill()
            self.child.join(timeout=5)
            if self.child.is_alive():
                raise SystemExit("Cannot reap model process")
            self.child.close()
            self.child = None

    def __call__(self, path, **options):
        if self.child is None:
            self.pipe, remote = self.context.Pipe()
            child = self.context.Process(target=_serve_model, args=(remote, self.infer))
            self.child = child
            try:
                child.start()
            finally:
                remote.close()
                if child.pid is None:
                    self.child = None
        try:
            if not self.pipe.poll(60) or self.pipe.recv() != "ready":
                raise TimeoutError("Model process failed to start")
            self.pipe.send((path, options))
            if not self.pipe.poll(self.timeout):
                raise TimeoutError("Inference deadline exceeded")
            turns = self.pipe.recv()
        except (OSError, EOFError):
            self._stop()
            raise
        if turns is None:
            raise RuntimeError("Model inference failed")
        return turns

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stop()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(180)
        try:
            reply = self.run_job()
        except Exception as exc:
            log.warning("Diarization request failed: %s", type(exc).__name__)
            reply = frame({"version": 1, "ok": False})
        try:
            self.wfile.write(reply)
        except OSError:
            log.warning("Diarization client disconnected")

    def run_job(self):
        req = receive(self.rfile)
        size, mode, options = req["size"], req["mode"], req["options"]
        if type(size) is not int or not 0 < size <= MAX_AUDIO:
            raise ValueError("Invalid size")
        if mode not in ("pyannote", "hybrid", "segments") or not isinstance(options, dict):
            raise ValueError("Invalid job")
        for key, value in options.items():
            if key not in COUNTS or type(value) is not int or not 1 <= value <= 128:
                raise ValueError("Invalid speaker count")
        base = intervals(req["intervals"], labels=False)
        with tempfile.TemporaryDirectory(prefix="diar-") as directory:
            path = Path(directory) / "audio.wav"
            with path.open("xb") as out:
                while size:
                    block = self.rfile.read(min(size, 256 * 1024))
                    if not block:
                        raise ValueError("Incomplete audio")
                    out.write(block)
                    size -= len(block)
            with wave.open(str(path), "rb") as wav:
                if wav.getframerate() != 16000 or wav.getnchannels() != 1 or not wav.getnframes():
                    raise ValueError("Expected 16 kHz mono PCM")
                wav.setpos(wav.getnframes() - 1)
                if len(wav.readframes(1)) != wav.getsampwidth():
                    raise ValueError("Truncated WAV")
            turns = self.server.infer(path, mode=mode, base_segments=base, **options)
            return frame({"version": 1, "ok": True,
                          "turns": [[s.start, s.end, s.speaker] for s in turns]})


class Worker(socketserver.UnixStreamServer):
    request_queue_size = 2

    def __init__(self, address, infer):
        self.infer = infer
        super().__init__(address, Handler)


def main():
    import torch

    if os.getenv("DIARIZATION_SOCKET") or not torch.cuda.is_available():
        raise SystemExit("Local CUDA worker required")
    address = Path(os.environ["DIARIZATION_LISTEN"])
    os.umask(0o077)
    if os.path.lexists(address):
        st = address.lstat()
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            raise SystemExit("Unexpected socket path")
        import socket
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(address))
            except ConnectionRefusedError:
                address.unlink()
            else:
                raise SystemExit("Worker already running")
    with stop_on_term(), Inference() as infer:
        with Worker(str(address), infer) as server:
            server.serve_forever()


if __name__ == "__main__":
    main()
