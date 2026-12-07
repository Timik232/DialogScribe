"""Hybrid diarization: automatic speaker count and VAD segmenter wiring."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest

import gigaam_transcriber.diarization as diarization_module
from gigaam_transcriber.diarization import SPEAKER_UNKNOWN, HybridDiarization, _model_cache

torch = pytest.importorskip("torch")

SAMPLE_RATE = 16000
SPEECH_FIXTURE = Path(__file__).parent / "fixtures" / "vad_speech_4s.wav"


class _PatternEmbeddingModel:
    """Returns a cluster embedding per call following ``pattern`` (speaker index)."""

    def __init__(self, pattern: list[int], n_clusters: int, noise: float = 0.02) -> None:
        rng = np.random.default_rng(0)
        self.directions = np.linalg.qr(rng.normal(size=(192, n_clusters)))[0].T
        self.pattern = list(pattern)
        self.noise = noise
        self.calls = 0

    def encode_batch(self, segment: torch.Tensor) -> torch.Tensor:
        index = self.pattern[self.calls % len(self.pattern)]
        self.calls += 1
        vector = self.directions[index] + self.noise * np.random.default_rng(self.calls).normal(
            size=192
        )
        return torch.tensor(vector / np.linalg.norm(vector), dtype=torch.float32).unsqueeze(0)


def _hybrid(
    monkeypatch: pytest.MonkeyPatch, pattern: list[int], n_clusters: int, seconds: float = 60.0
) -> HybridDiarization:
    _model_cache.release()  # the key is shared across tests; each test brings its own model
    hybrid = HybridDiarization(device="cpu")
    fake_model = _PatternEmbeddingModel(pattern, n_clusters)
    # same wiring as test_diarization_alignment_cache: the model lives in the process cache
    _model_cache.get_or_load(hybrid._cache_key(), lambda: fake_model)
    waveform = torch.zeros(1, int(seconds * SAMPLE_RATE))
    monkeypatch.setattr("torchaudio.load", lambda path: (waveform, SAMPLE_RATE))
    return hybrid


def _turns(
    n_turns: int, turn_seconds: float = 2.0, gap_seconds: float = 1.0
) -> list[tuple[float, float]]:
    step = turn_seconds + gap_seconds
    return [(float(i * step), float(i * step + turn_seconds)) for i in range(n_turns)]


def test_auto_count_two_speakers(monkeypatch: pytest.MonkeyPatch) -> None:
    hybrid = _hybrid(monkeypatch, pattern=[0, 1], n_clusters=2)
    segments = _turns(6)
    result = hybrid.diarize("fake.wav", segments, num_speakers=None)
    assert [segment.speaker for segment in result] == [
        "Спикер №1",
        "Спикер №2",
        "Спикер №1",
        "Спикер №2",
        "Спикер №1",
        "Спикер №2",
    ]
    assert [(segment.start, segment.end) for segment in result] == segments


def test_auto_count_three_speakers(monkeypatch: pytest.MonkeyPatch) -> None:
    hybrid = _hybrid(monkeypatch, pattern=[0, 1, 2, 2, 1, 0], n_clusters=3)
    # 6 s of speech per speaker: above the 5 s floor below which a cluster joins its nearest
    result = hybrid.diarize("fake.wav", _turns(6, turn_seconds=3.0), num_speakers=None)
    assert [segment.speaker for segment in result] == [
        "Спикер №1",
        "Спикер №2",
        "Спикер №3",
        "Спикер №3",
        "Спикер №2",
        "Спикер №1",
    ]


def test_auto_count_single_speaker_does_not_invent_a_second_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the legacy default (always 2 clusters) split a monologue in two
    hybrid = _hybrid(monkeypatch, pattern=[0], n_clusters=1)
    result = hybrid.diarize("fake.wav", _turns(6), num_speakers=None)
    assert {segment.speaker for segment in result} == {"Спикер №1"}


def test_fixed_count_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    hybrid = _hybrid(monkeypatch, pattern=[0, 1], n_clusters=2)
    result = hybrid.diarize("fake.wav", _turns(4), num_speakers=2)
    assert [segment.speaker for segment in result] == [
        "Спикер №1",
        "Спикер №2",
        "Спикер №1",
        "Спикер №2",
    ]
    assert all(segment.speaker != SPEAKER_UNKNOWN for segment in result)


def test_method_off_restores_legacy_two_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diarization_module, "HYBRID_SPEAKER_COUNT_METHOD", "off")
    hybrid = _hybrid(monkeypatch, pattern=[0], n_clusters=1)
    result = hybrid.diarize("fake.wav", _turns(3), num_speakers=None)
    assert {segment.speaker for segment in result} == {"Спикер №1", "Спикер №2"}


def test_short_segments_inherit_nearest_labelled_neighbour(monkeypatch: pytest.MonkeyPatch) -> None:
    hybrid = _hybrid(monkeypatch, pattern=[0, 1], n_clusters=2)
    # the 0.3 s segment in the middle is too short for an embedding; the two labelled
    # neighbours carry 6 s each (above the 5 s floor that would merge them into one cluster)
    segments = [(0.0, 6.0), (6.2, 6.5), (9.0, 15.0)]
    result = hybrid.diarize("fake.wav", segments, num_speakers=None)
    assert [segment.speaker for segment in result] == ["Спикер №1", "Спикер №1", "Спикер №2"]
    assert hybrid._embedding_model.calls == 2


def test_release_releases_vad_cache() -> None:
    from gigaam_transcriber.gigaam_vad import get_vad, release_vad_cache

    get_vad(device="cpu")
    diarization_module.release_diarization_models()
    assert release_vad_cache() == []


def test_segmentation_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from gigaam_transcriber import segmentation

    class _Processor:
        def __init__(self) -> None:
            self.calls = 0

        def split_by_silence(self, path) -> list[tuple[float, float]]:
            self.calls += 1
            return [(0.0, 1.0)]

    processor = _Processor()
    assert segmentation.hybrid_speech_segments("x.wav", processor, segmenter="silence") == [
        (0.0, 1.0)
    ]
    assert processor.calls == 1
    segmentation.hybrid_speech_segments("x.wav", processor, segmenter="bogus")
    assert processor.calls == 2  # unknown name -> silence splitter

    monkeypatch.setattr(segmentation, "gigaam_vad_segments", lambda *args, **kwargs: [(0.5, 2.5)])
    assert segmentation.hybrid_speech_segments("x.wav", processor, segmenter="gigaam_vad") == [
        (0.5, 2.5)
    ]
    assert processor.calls == 2

    def _boom(*args, **kwargs):
        raise RuntimeError("weights missing")

    monkeypatch.setattr(segmentation, "gigaam_vad_segments", _boom)
    assert segmentation.hybrid_speech_segments("x.wav", processor, segmenter="gigaam_vad") == [
        (0.0, 1.0)
    ]
    assert processor.calls == 3  # VAD failure falls back to the silence splitter


def test_tone_file_gives_no_vad_segments(tmp_path: Path) -> None:
    """A pure tone is not speech: the file-level entry point returns nothing for it
    (the real-speech positive control is in test_gigaam_vad.py)."""
    import soundfile as sf

    from gigaam_transcriber.gigaam_vad import release_vad_cache
    from gigaam_transcriber.segmentation import gigaam_vad_segments

    # 3 s of a tone followed by 1 s of digital silence
    torch.manual_seed(0)
    tone = 0.3 * torch.sin(2 * torch.pi * 140.0 * torch.arange(0, 3.0, 1 / SAMPLE_RATE))
    path = tmp_path / "probe.wav"
    sf.write(str(path), torch.cat([tone, torch.zeros(SAMPLE_RATE)]).numpy(), SAMPLE_RATE)
    assert gigaam_vad_segments(path) == []
    release_vad_cache()


def test_default_segmenter_runs_the_vad_on_a_speech_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the default segmenter a real speech file goes through the VAD, not the silence splitter."""
    from gigaam_transcriber import segmentation
    from gigaam_transcriber.gigaam_vad import release_vad_cache

    class _Never:
        def split_by_silence(self, path: object) -> list[tuple[float, float]]:
            raise AssertionError("the silence splitter must not be called")

    monkeypatch.setattr(segmentation, "HYBRID_SEGMENTER", "gigaam_vad")
    silence = cast(segmentation.AudioProcessor, _Never())
    try:
        assert segmentation.hybrid_speech_segments(SPEECH_FIXTURE, silence) == [(0.0, 4.0)]
    finally:
        release_vad_cache()
