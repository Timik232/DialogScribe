import multiprocessing
import os
import signal
import socket
import subprocess
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from gigaam_transcriber import GigaAMTranscriber, SpeakerSegment
from gigaam_transcriber.exceptions import DiarizationError

WAV = Path(__file__).parent / "fixtures" / "vad_speech_4s.wav"


def _blocking_inference(path, mode):
    if mode == "hang":
        threading.Event().wait()
    return [SpeakerSegment(0, 1, "A")]


def _hold_job(channel, **options):
    channel.send(os.getpid())
    threading.Event().wait()


def _run_listener(channel):
    from gigaam_transcriber.diarization_worker import Inference, stop_on_term

    with stop_on_term(), Inference(_hold_job) as infer:
        infer(channel)


def test_sigterm_reaps_inflight_child():
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    listener = context.Process(target=_run_listener, args=(send,))
    listener.start()
    send.close()
    try:
        assert receive.poll(20)
        pid = receive.recv()
        os.kill(listener.pid, signal.SIGTERM)
        listener.join(8)
        assert listener.exitcode == 0
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        receive.close()
        if listener.is_alive():
            listener.kill()
            listener.join(5)


def test_stalled_inference_is_replaced():
    from gigaam_transcriber.diarization_worker import Inference

    with Inference(_blocking_inference, timeout=1, context=multiprocessing.get_context("spawn")) as infer:
        with pytest.raises(TimeoutError):
            infer(WAV, mode="hang")
        infer.timeout = 20
        assert infer(WAV, mode="hybrid") == [SpeakerSegment(0, 1, "A")]


def test_rf64_is_normalized_for_remote_inference(tmp_path, monkeypatch):
    source = tmp_path / "rf64.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(WAV), "-rf64", "always", str(source)],
        check=True,
    )
    assert source.read_bytes()[:4] == b"RF64"
    monkeypatch.setenv("DIARIZATION_SOCKET", str(tmp_path / "gpu.sock"))
    transcriber = GigaAMTranscriber(cache_dir=tmp_path)
    assert transcriber._prepare_audio(source, needs_turns=False) == (source, None)
    path, temporary = transcriber._prepare_audio(source)
    try:
        with wave.open(str(path)) as audio, wave.open(str(WAV)) as reference:
            assert audio.readframes(audio.getnframes()) == reference.readframes(reference.getnframes())
    finally:
        if temporary is not None:
            temporary.unlink()


def test_remote_float_wav_needs_pcm(tmp_path, monkeypatch):
    monkeypatch.setenv("DIARIZATION_SOCKET", str(tmp_path / "gpu.sock"))
    transcriber = GigaAMTranscriber(cache_dir=tmp_path)
    processor = transcriber.audio_processor
    info = {"sample_rate": 16000, "channels": 1, "codec": "pcm_f32le"}
    monkeypatch.setattr(processor, "get_media_info", lambda path: info)
    monkeypatch.setattr(processor, "normalize", lambda path, denoise: WAV)
    assert transcriber._prepare_audio(tmp_path / "float.wav") == (WAV, WAV)


def test_remote_without_hf_keeps_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("DIARIZATION_SOCKET", str(tmp_path / "worker.sock"))
    transcriber = GigaAMTranscriber(cache_dir=tmp_path)
    calls = []

    def segments(path, mode, **kwargs):
        calls.append(mode)
        if mode == "pyannote":
            raise DiarizationError("unavailable")
        return [SpeakerSegment(0, 1, "A")]

    monkeypatch.setattr(transcriber, "_get_speaker_segments", segments)
    job = SimpleNamespace(public={}, stage=lambda *_: None)
    assert transcriber._job_turns(WAV, "pyannote", job, {})[0].speaker == "A"
    assert calls == ["pyannote", "hybrid"]
    assert job.public["effective_mode"] == "hybrid"


@pytest.mark.parametrize("mode", ["pyannote", "hybrid", "segments"])
def test_socket_roundtrip(tmp_path, monkeypatch, mode):
    from gigaam_transcriber.diarization_worker import Worker

    address = str(tmp_path / "gpu.sock")
    seen = []

    def infer(path, mode, base_segments, **options):
        assert path.read_bytes() == WAV.read_bytes()
        assert options["num_speakers"] == 2
        assert [(s.start, s.end) for s in base_segments] == [(0, 1)]
        seen.append((mode, path))
        return [SpeakerSegment(0.1, 0.9, None if mode == "segments" else "A")]

    monkeypatch.setenv("DIARIZATION_SOCKET", address)
    with Worker(address, infer) as server:
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        result = GigaAMTranscriber(cache_dir=tmp_path)._get_speaker_segments(
            WAV, mode, [SimpleNamespace(start=0, end=1)], num_speakers=2,
        )
        thread.join(timeout=3)
    assert not thread.is_alive()
    assert seen[0][0] == mode and not seen[0][1].exists()
    assert result == [SpeakerSegment(0.1, 0.9, None if mode == "segments" else "A")]


def test_unavailable_is_not_silently_local(tmp_path, monkeypatch):
    monkeypatch.setenv("DIARIZATION_SOCKET", str(tmp_path / "missing.sock"))
    with pytest.raises(DiarizationError):
        GigaAMTranscriber(cache_dir=tmp_path)._get_speaker_segments(WAV, "segments")


@pytest.mark.parametrize("bad", [b"", b"not-a-wav", WAV.read_bytes()[:-100]])
def test_invalid_audio_never_reaches_inference(tmp_path, bad):
    from gigaam_transcriber.diarization_rpc import frame, receive
    from gigaam_transcriber.diarization_worker import Worker

    address = str(tmp_path / "test.sock")
    calls = []
    with Worker(address, lambda *a, **k: calls.append(a)) as server:
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(3)
            conn.connect(address)
            conn.sendall(frame({"version": 1, "size": len(bad), "mode": "pyannote",
                                "options": {}, "intervals": []}) + bad)
            with conn.makefile("rb") as reader:
                assert receive(reader)["ok"] is False
        thread.join(timeout=3)
    assert not calls and not thread.is_alive()
