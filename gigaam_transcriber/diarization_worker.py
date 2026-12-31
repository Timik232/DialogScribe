"""Private single-job GPU service. No network listener, database or ASR credentials."""
from __future__ import annotations

import logging
import os
import socketserver
import stat
import tempfile
import wave
from pathlib import Path

from .diarization_rpc import COUNTS, MAX_AUDIO, frame, intervals, receive

log = logging.getLogger(__name__)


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

    from .transcriber import GigaAMTranscriber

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
    with GigaAMTranscriber() as transcriber:
        with Worker(str(address), transcriber._get_speaker_segments) as server:
            server.serve_forever()


if __name__ == "__main__":
    main()
