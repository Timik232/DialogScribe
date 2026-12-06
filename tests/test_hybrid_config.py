"""Hybrid diarization settings: an invalid ``DIARIZATION_*`` value falls back to its default.

An unknown ``DIARIZATION_SPEAKER_COUNT_METHOD`` used to break every hybrid request and a
non-numeric threshold broke the import itself; now the value is replaced once at import
time with a warning, the same way an unknown ``DIARIZATION_HYBRID_SEGMENTER`` degrades to
the silence splitter.  Runs without torch and scikit-learn (the CI python image has neither).
"""

from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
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


def test_vad_without_speech_falls_back_to_the_silence_splitter(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No failure, but an empty VAD result: the transcript must not silently come out empty."""

    class _Silence:
        calls = 0

        def split_by_silence(self, path: object) -> list[tuple[float, float]]:
            self.calls += 1
            return [(0.0, 1.0)]

    monkeypatch.setattr(segmentation_module, "gigaam_vad_segments", lambda *args, **kwargs: [])
    silence = _Silence()
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.segmentation"):
        segments = segmentation_module.hybrid_speech_segments(
            "quiet.wav", cast(segmentation_module.AudioProcessor, silence), segmenter="gigaam_vad"
        )

    assert segments == [(0.0, 1.0)]
    assert silence.calls == 1
    (record,) = [r for r in caplog.records if r.name == "gigaam_transcriber.segmentation"]
    assert "GigaAM VAD found no speech in quiet.wav" in record.getMessage()


def test_no_speech_and_a_failing_silence_splitter_gives_no_segments(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Digital silence: the level splitter divides by zero (master failed the request)."""

    monkeypatch.setattr(segmentation_module, "gigaam_vad_segments", lambda *args, **kwargs: [])
    silence = cast(segmentation_module.AudioProcessor, _Overflow())
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.segmentation"):
        segments = segmentation_module.hybrid_speech_segments(
            "mute.wav", silence, segmenter="gigaam_vad"
        )

    assert segments == []
    messages = [
        r.getMessage() for r in caplog.records if r.name == "gigaam_transcriber.segmentation"
    ]
    assert len(messages) == 2
    assert "GigaAM VAD found no speech in mute.wav" in messages[0]
    assert messages[1] == (
        "Silence splitter failed too (OverflowError: division by zero); no speech segments"
    )


class _Overflow:
    def split_by_silence(self, path: object) -> list[tuple[float, float]]:
        raise OverflowError("division by zero")


VAD_DEFAULTS = {
    "VAD_MIN_SPEECH_SECONDS": 0.25,
    "VAD_MIN_SILENCE_SECONDS": 0.5,
    "VAD_PAD_SECONDS": 0.3,
    "VAD_MAX_SEGMENT_SECONDS": 15.0,
}


@pytest.fixture
def reloaded_segmentation(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., types.ModuleType]]:
    """The VAD constants are read at import, so each case reloads the module with its own env."""

    def _reload(**env: str) -> types.ModuleType:
        for name in VAD_DEFAULTS:
            monkeypatch.delenv("DIARIZATION_" + name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(segmentation_module)

    yield _reload
    monkeypatch.undo()
    importlib.reload(segmentation_module)


def test_vad_defaults_when_nothing_is_set(
    reloaded_segmentation: Callable[..., types.ModuleType], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
        module = reloaded_segmentation()
    assert {name: getattr(module, name) for name in VAD_DEFAULTS} == VAD_DEFAULTS
    assert not caplog.records


@pytest.mark.parametrize("value", ["", "  "])
@pytest.mark.parametrize("name", list(VAD_DEFAULTS))
def test_empty_vad_number_means_default_without_warning(
    name: str,
    value: str,
    reloaded_segmentation: Callable[..., types.ModuleType],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
        module = reloaded_segmentation(**{"DIARIZATION_" + name: value})
    assert getattr(module, name) == VAD_DEFAULTS[name]
    assert not caplog.records


@pytest.mark.parametrize(
    ("name", "bad_values"),
    [
        ("VAD_MIN_SPEECH_SECONDS", ["abc", "nan", "inf", "0.04", "2.1", "-1"]),
        ("VAD_MIN_SILENCE_SECONDS", ["abc", "inf", "0.09", "3.1", "-5"]),
        ("VAD_PAD_SECONDS", ["abc", "nan", "-0.1", "1.1"]),
        ("VAD_MAX_SEGMENT_SECONDS", ["abc", "inf", "2.9", "61", "0"]),
    ],
)
def test_invalid_vad_numbers_fall_back_to_defaults(
    name: str,
    bad_values: list[str],
    reloaded_segmentation: Callable[..., types.ModuleType],
    caplog: pytest.LogCaptureFixture,
) -> None:
    env_name = "DIARIZATION_" + name
    for value in bad_values:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.diarization"):
            module = reloaded_segmentation(**{env_name: value})
        assert getattr(module, name) == VAD_DEFAULTS[name], (name, value)
        assert env_name in caplog.text, (name, value)
        others = {n: getattr(module, n) for n in VAD_DEFAULTS if n != name}
        assert others == {n: v for n, v in VAD_DEFAULTS.items() if n != name}, (name, value)


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("VAD_MIN_SPEECH_SECONDS", "0.05", 0.05),
        ("VAD_MIN_SPEECH_SECONDS", "2", 2.0),
        ("VAD_MIN_SILENCE_SECONDS", "0.1", 0.1),
        ("VAD_MIN_SILENCE_SECONDS", "3", 3.0),
        ("VAD_PAD_SECONDS", "0", 0.0),
        ("VAD_PAD_SECONDS", "1", 1.0),
        ("VAD_MAX_SEGMENT_SECONDS", "3", 3.0),
        ("VAD_MAX_SEGMENT_SECONDS", "5", 5.0),
        ("VAD_MAX_SEGMENT_SECONDS", "60", 60.0),
    ],
)
def test_documented_vad_range_is_accepted(
    name: str,
    value: str,
    expected: float,
    reloaded_segmentation: Callable[..., types.ModuleType],
) -> None:
    module = reloaded_segmentation(**{"DIARIZATION_" + name: value})
    assert getattr(module, name) == expected


def test_empty_segmenter_means_default() -> None:
    """``DIARIZATION_HYBRID_SEGMENTER="  "`` used to select the silence splitter."""
    env = {**os.environ, "DIARIZATION_HYBRID_SEGMENTER": "  "}
    result = subprocess.run(
        [sys.executable, "-c", "import gigaam_transcriber.diarization as d; print(d.HYBRID_SEGMENTER)"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.strip() == "gigaam_vad"


def test_blank_segmenter_argument_means_default(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``segmenter="  "`` used to select the silence splitter with a confusing warning."""

    class _Never:
        def split_by_silence(self, path: object) -> list[tuple[float, float]]:
            raise AssertionError("the silence splitter must not be called")

    monkeypatch.setattr(segmentation_module, "HYBRID_SEGMENTER", "gigaam_vad")
    monkeypatch.setattr(
        segmentation_module, "gigaam_vad_segments", lambda *args, **kwargs: [(0.0, 1.0)]
    )
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.segmentation"):
        segments = segmentation_module.hybrid_speech_segments(
            "x.wav", cast(segmentation_module.AudioProcessor, _Never()), segmenter="  "
        )
    assert segments == [(0.0, 1.0)]
    assert not caplog.records
