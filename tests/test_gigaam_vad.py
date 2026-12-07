"""GigaAM v4 VAD (plain-torch implementation): timestamps, packaging integrity, inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from gigaam_transcriber import gigaam_vad  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "gigaam_vad_golden.json"


def test_speech_timestamps_merges_short_pauses() -> None:
    # 0.40 s speech, 0.20 s pause, 0.40 s speech; a 0.5 s min_silence keeps one interval
    probs = [0.9] * 10 + [0.0] * 5 + [0.9] * 10
    assert gigaam_vad.speech_timestamps(probs, min_silence_seconds=0.5) == [(0.0, 1.0)]
    assert gigaam_vad.speech_timestamps(probs, min_silence_seconds=0.2) == [
        (0.0, 0.4),
        (pytest.approx(0.6), 1.0),
    ]


def test_speech_timestamps_drops_short_speech_and_uses_hysteresis() -> None:
    # a 3-step blip is shorter than min_speech (0.25 s = 6.25 steps); a "maybe" step
    # (0.4: below threshold, not below neg_threshold) does not end the speech
    probs = [0.9] * 3 + [0.0] * 20 + [0.9] * 8 + [0.4] * 3 + [0.9] * 8 + [0.0] * 20
    segments = gigaam_vad.speech_timestamps(probs, duration_seconds=len(probs) * 0.04)
    assert segments == [(23 * 0.04, 42 * 0.04)]


def test_speech_timestamps_open_tail_is_cut_at_duration() -> None:
    probs = [0.0] * 30 + [0.9] * 20
    segments = gigaam_vad.speech_timestamps(probs, duration_seconds=2.0)
    assert segments == [(30 * 0.04, 2.0)]
    assert gigaam_vad.speech_timestamps([]) == []


def test_postprocess_segments_pads_merges_and_caps() -> None:
    segments = [(1.0, 2.0), (2.25, 2.5), (5.0, 22.0), (40.0, 41.0)]
    # padding 0.2 s turns the 0.25 s gap into an overlap -> merge; 17 s speech is cut in 15 s
    assert gigaam_vad.postprocess_segments(segments, duration=60.0) == [
        (0.8, 2.7),
        (4.8, 19.8),
        (19.8, 22.2),
        (39.8, 41.2),
    ]
    assert gigaam_vad.postprocess_segments([(0.0, 1.0)], duration=0.5) == [(0.0, 0.5)]


def test_vad_golden_probabilities() -> None:
    """Regression guard for the inference graph on a deterministic synthetic signal."""
    golden = json.loads(GOLDEN.read_text())
    generator = torch.Generator().manual_seed(golden["seed"])
    t = torch.arange(0, golden["seconds"], 1.0 / gigaam_vad.SAMPLE_RATE)
    signal = torch.sin(2 * torch.pi * 180.0 * t) * (0.5 + 0.5 * torch.sin(2 * torch.pi * 3.0 * t))
    signal += 0.05 * torch.randn(t.shape, generator=generator)
    vad = gigaam_vad.GigaAMVAD(device="cpu")
    probs = vad.speech_probs(signal)
    assert probs.numel() == golden["n_steps"]
    reference = torch.tensor(golden["probs"])
    assert (probs - reference).abs().max().item() < 1e-4


def test_vad_silence_and_a_pure_tone_are_not_speech() -> None:
    """Digital silence and a pure tone (not speech) give no segments at all."""
    vad = gigaam_vad.GigaAMVAD(device="cpu")
    silence = torch.zeros(2 * gigaam_vad.SAMPLE_RATE)
    assert not vad.speech_segments(silence)
    tone = torch.sin(2 * torch.pi * 140.0 * torch.arange(0, 3.0, 1 / gigaam_vad.SAMPLE_RATE))
    probs = vad.speech_probs(tone)
    assert probs.shape == (75,)  # 3 s on the 40 ms grid
    assert float(probs.max()) < 0.5
    assert vad.speech_segments(tone, min_silence_seconds=0.3) == []


def test_vad_detects_real_speech_and_ignores_the_silent_tail(tmp_path: Path) -> None:
    """Positive control: a real 4 s speech clip must be detected, also before digital silence.

    The golden and tone tests only show that non-speech scores low; without this test
    a model that never fires would pass the whole file.
    """
    import numpy as np
    import soundfile as sf

    from gigaam_transcriber import segmentation

    wave, sample_rate = sf.read(FIXTURES / "vad_speech_4s.wav", dtype="float32")
    assert sample_rate == gigaam_vad.SAMPLE_RATE
    vad = gigaam_vad.GigaAMVAD(device="cpu")
    assert vad.speech_segments(torch.from_numpy(wave)) == [(0.0, 4.0)]

    padded = np.concatenate([wave, np.zeros(2 * sample_rate, dtype="float32")])
    path = tmp_path / "speech_then_silence.wav"
    sf.write(str(path), padded, sample_rate, subtype="PCM_16")
    segments = segmentation.gigaam_vad_segments(path)  # the production parameters
    assert segments, "speech must survive two seconds of digital silence after it"
    speech = sum(end - start for start, end in segments)
    assert speech >= 3.8
    assert max(end for _, end in segments) <= 4.0 + segmentation.VAD_PAD_SECONDS + 0.05


def test_log_mel_blocks_match_the_whole_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Featurization in blocks (the memory bound for long recordings) must equal the whole-file one.

    Not bit-identical: the FFT is not invariant to the batch length, so single frames
    differ in the last float32 bit (|diff| <= 5e-7 on log-mel).
    """
    vad = gigaam_vad.GigaAMVAD(device="cpu")
    generator = torch.Generator().manual_seed(7)
    wave = torch.randn(5 * gigaam_vad.SAMPLE_RATE, generator=generator) * 0.1  # 499 frames
    featurizer = vad.model.preprocessor.featurizer[0]
    reference = featurizer(wave[None])
    assert reference.shape[-1] == 1 + (wave.numel() - gigaam_vad.N_FFT) // gigaam_vad.HOP_LENGTH
    for block_frames in (1, 7, 200, 249, 250, 499, 500, 501):
        chunked = vad._log_mel(wave, block_samples=block_frames * gigaam_vad.HOP_LENGTH)
        assert chunked.shape == reference.shape, block_frames
        assert (chunked - reference).abs().max().item() < 1e-5, block_frames
    # the whole pipeline with a two-second block instead of the ten-minute default
    probs = vad.speech_probs(wave)
    monkeypatch.setattr(gigaam_vad, "FEATURIZE_SECONDS", 2.0)
    assert torch.allclose(vad.speech_probs(wave), probs, rtol=0, atol=1e-5)


def test_packaged_checkpoint_is_hash_pinned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert (
        gigaam_vad.sha256_file(gigaam_vad.DEFAULT_CHECKPOINT)
        == gigaam_vad.PACKAGED_CHECKPOINT_SHA256
    )
    # a flipped byte in what claims to be the packaged weights must be refused before torch.load
    payload = bytearray(gigaam_vad.DEFAULT_CHECKPOINT.read_bytes())
    payload[-1] ^= 0xFF
    corrupted = tmp_path / "gigaam_vad_v4.pt"
    corrupted.write_bytes(bytes(payload))
    monkeypatch.setattr(gigaam_vad, "DEFAULT_CHECKPOINT", corrupted)
    with pytest.raises(ValueError, match="corrupted"):
        gigaam_vad.GigaAMVAD(checkpoint=corrupted)


def test_get_vad_is_cached_and_releasable() -> None:
    gigaam_vad.release_vad_cache()
    first = gigaam_vad.get_vad(device="cpu")
    assert gigaam_vad.get_vad(device="cpu") is first
    assert gigaam_vad.release_vad_cache() == [f"gigaam_vad:{first.checkpoint.resolve()}@cpu"]
    assert gigaam_vad.get_vad(device="cpu") is not first
    gigaam_vad.release_vad_cache()


def test_release_diarization_models_reports_the_vad_entry() -> None:
    from gigaam_transcriber import diarization

    diarization.release_diarization_models()
    first = gigaam_vad.get_vad(device="cpu")
    released = diarization.release_diarization_models()
    # the transcriber's cleanup() logs "nothing to release" unless the VAD entry is reported
    assert f"gigaam_vad:{first.checkpoint.resolve()}@cpu" in released
    assert gigaam_vad.release_vad_cache() == []


def test_windowing_constants() -> None:
    assert gigaam_vad.STEP_SECONDS == pytest.approx(0.04)
    assert gigaam_vad.WINDOW_FRAMES == 1000
    assert gigaam_vad.N_MELS == 64
