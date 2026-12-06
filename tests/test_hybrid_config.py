"""Hybrid diarization settings: an invalid ``DIARIZATION_*`` value falls back to its default.

An unknown ``DIARIZATION_SPEAKER_COUNT_METHOD`` used to break every hybrid request and a
non-numeric threshold broke the import itself; now the value is replaced once at import
time with a warning, the same way an unknown ``DIARIZATION_HYBRID_SEGMENTER`` degrades to
the silence splitter.  Runs without torch and scikit-learn (the CI python image has neither).
"""

from __future__ import annotations

import logging
from typing import cast

import pytest

import gigaam_transcriber.diarization as diarization_module
import gigaam_transcriber.segmentation as segmentation_module

DEFAULTS = {
    "method": "threshold",
    "threshold": 0.7,
    "max_speakers": 8,
    "min_cluster_seconds": 5.0,
    "reliable_segment_seconds": 2.0,
}


def _settings(**env: str) -> dict:
    return diarization_module._hybrid_settings(environ=env)


def test_defaults_when_nothing_is_set() -> None:
    assert _settings() == DEFAULTS


def test_module_constants_come_from_the_settings() -> None:
    assert (
        diarization_module.HYBRID_SPEAKER_COUNT_METHOD
        in diarization_module.HYBRID_SPEAKER_COUNT_METHODS
    )
    assert diarization_module.HYBRID_SPEAKER_COUNT_THRESHOLD == pytest.approx(0.7)
    assert diarization_module.HYBRID_MAX_SPEAKERS == 8


@pytest.mark.parametrize("value", ["foo", "none", "2", "eigengapp"])
def test_unknown_method_falls_back_to_threshold(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
        settings = _settings(DIARIZATION_SPEAKER_COUNT_METHOD=value)
    assert settings["method"] == "threshold"
    assert "DIARIZATION_SPEAKER_COUNT_METHOD" in caplog.text
    assert repr(value) in caplog.text


@pytest.mark.parametrize("value", ["", "  "])
def test_empty_method_means_default_without_warning(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
        assert _settings(DIARIZATION_SPEAKER_COUNT_METHOD=value) == DEFAULTS
    assert not caplog.records


@pytest.mark.parametrize(
    "name",
    [
        "DIARIZATION_SPEAKER_COUNT_THRESHOLD",
        "DIARIZATION_MAX_SPEAKERS",
        "DIARIZATION_MIN_CLUSTER_SECONDS",
        "DIARIZATION_RELIABLE_SEGMENT_SECONDS",
    ],
)
def test_empty_number_means_default_without_warning(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
        assert _settings(**{name: "  "}) == DEFAULTS
    assert not caplog.records


@pytest.mark.parametrize("value", ["off", "EIGENGAP", " Threshold "])
def test_method_is_normalised(value: str) -> None:
    assert _settings(DIARIZATION_SPEAKER_COUNT_METHOD=value)["method"] == value.strip().lower()


@pytest.mark.parametrize(
    ("name", "key", "bad_values"),
    [
        (
            "DIARIZATION_SPEAKER_COUNT_THRESHOLD",
            "threshold",
            ["abc", "nan", "inf", "0.29", "0.91", "-1"],
        ),
        ("DIARIZATION_MAX_SPEAKERS", "max_speakers", ["abc", "1", "17", "8.5"]),
        ("DIARIZATION_MIN_CLUSTER_SECONDS", "min_cluster_seconds", ["abc", "-0.5", "31", "nan"]),
        (
            "DIARIZATION_RELIABLE_SEGMENT_SECONDS",
            "reliable_segment_seconds",
            ["abc", "0.49", "5.1", "inf"],
        ),
    ],
)
def test_invalid_numbers_fall_back_to_defaults(
    name: str, key: str, bad_values: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    for value in bad_values:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
            settings = _settings(**{name: value})
        assert settings[key] == DEFAULTS[key], (name, value)
        assert name in caplog.text, (name, value)
        others = {k: v for k, v in settings.items() if k != key}
        assert others == {k: v for k, v in DEFAULTS.items() if k != key}, (name, value)


@pytest.mark.parametrize(
    ("name", "key", "value", "expected"),
    [
        ("DIARIZATION_SPEAKER_COUNT_THRESHOLD", "threshold", "0.3", 0.3),
        ("DIARIZATION_SPEAKER_COUNT_THRESHOLD", "threshold", "0.9", 0.9),
        ("DIARIZATION_SPEAKER_COUNT_THRESHOLD", "threshold", "0.72", 0.72),
        ("DIARIZATION_MAX_SPEAKERS", "max_speakers", "16", 16),
        ("DIARIZATION_MAX_SPEAKERS", "max_speakers", "2", 2),
        ("DIARIZATION_MIN_CLUSTER_SECONDS", "min_cluster_seconds", "0", 0.0),
        ("DIARIZATION_MIN_CLUSTER_SECONDS", "min_cluster_seconds", "30", 30.0),
        ("DIARIZATION_RELIABLE_SEGMENT_SECONDS", "reliable_segment_seconds", "0.5", 0.5),
        ("DIARIZATION_RELIABLE_SEGMENT_SECONDS", "reliable_segment_seconds", "5", 5.0),
    ],
)
def test_documented_range_is_accepted(name: str, key: str, value: str, expected: float) -> None:
    settings = _settings(**{name: value})
    assert settings[key] == expected
    assert isinstance(settings[key], type(DEFAULTS[key]))


def test_vad_fallback_warning_is_one_bounded_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _LoadError(Exception):
        pass

    def _fail(*args: object, **kwargs: object) -> list[tuple[float, float]]:
        keys = " ".join(f"layer_{i}.weight" for i in range(200))
        raise _LoadError(
            f"Error(s) in loading state_dict:\n\tmissing keys: {keys}\n\t(unexpected keys above)"
        )

    class _Silence:
        def split_by_silence(self, path: object) -> list[tuple[float, float]]:
            return [(0.0, 1.0)]

    monkeypatch.setattr(segmentation_module, "gigaam_vad_segments", _fail)
    silence = cast(segmentation_module.AudioProcessor, _Silence())
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.segmentation"):
        segments = segmentation_module.hybrid_speech_segments(
            "x.wav", silence, segmenter="gigaam_vad"
        )

    assert segments == [(0.0, 1.0)]
    (record,) = [r for r in caplog.records if r.name == "gigaam_transcriber.segmentation"]
    message = record.getMessage()
    assert message.startswith(
        "GigaAM VAD segmentation failed (_LoadError: Error(s) in loading state_dict:"
    )
    assert "\n" not in message
    assert "\t" not in message
    assert len(message) < 400
