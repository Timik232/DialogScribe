"""Speech segmentation for hybrid diarization.

``DIARIZATION_HYBRID_SEGMENTER`` selects the front end that turns a recording
into the speech intervals the hybrid diarizer clusters:

* ``gigaam_vad`` — neural voice activity detector (GigaAM v4, ``gigaam_vad.py``);
* ``silence`` — legacy adaptive silence threshold (``AudioProcessor.split_by_silence``).

Both yield ``(start, end)`` seconds with 300 ms padding and a 15 s length cap, so
the embedding/clustering stage sees comparable input.  Any VAD failure (missing
torch, corrupted weights, unreadable audio) falls back to the silence splitter:
diarization must not fail because of its front end.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .audio_processor import AudioProcessor
from .diarization import HYBRID_SEGMENTER, _env_number

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
VAD_THRESHOLD = 0.5
VAD_NEG_THRESHOLD = 0.35
# Validated like the speaker-count settings (ranges as in the README): a typo or a value
# out of range is logged once at import and replaced by the default, empty means unset.
VAD_MIN_SPEECH_SECONDS = _env_number(
    os.environ, "DIARIZATION_VAD_MIN_SPEECH_SECONDS", 0.25, 0.05, 2.0
)
VAD_MIN_SILENCE_SECONDS = _env_number(
    os.environ, "DIARIZATION_VAD_MIN_SILENCE_SECONDS", 0.5, 0.1, 3.0
)
VAD_PAD_SECONDS = _env_number(os.environ, "DIARIZATION_VAD_PAD_SECONDS", 0.3, 0.0, 1.0)
VAD_MAX_SEGMENT_SECONDS = _env_number(
    os.environ, "DIARIZATION_VAD_MAX_SEGMENT_SECONDS", 15.0, 3.0, 60.0
)


def gigaam_vad_segments(
    audio_path: Path | str, device: str = "cpu", **overrides: float
) -> list[tuple[float, float]]:
    """Speech intervals from the GigaAM v4 VAD for a 16 kHz-capable audio file."""
    import torchaudio

    from .gigaam_vad import get_vad

    waveform, sample_rate = torchaudio.load(str(audio_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)(waveform)
    vad = get_vad(device=device)
    params = {
        "threshold": VAD_THRESHOLD,
        "neg_threshold": VAD_NEG_THRESHOLD,
        "min_speech_seconds": VAD_MIN_SPEECH_SECONDS,
        "min_silence_seconds": VAD_MIN_SILENCE_SECONDS,
        "pad_seconds": VAD_PAD_SECONDS,
        "max_segment_seconds": VAD_MAX_SEGMENT_SECONDS,
    }
    params.update(overrides)
    return vad.speech_segments(waveform[0], **params)


def hybrid_speech_segments(
    audio_path: Path | str,
    audio_processor: AudioProcessor,
    device: str = "cpu",
    segmenter: str | None = None,
) -> list[tuple[float, float]]:
    """Speech intervals for hybrid diarization according to ``segmenter`` (env by default)."""
    # A blank argument means "not specified", exactly like a blank environment value.
    segmenter = (segmenter or HYBRID_SEGMENTER).strip().lower() or HYBRID_SEGMENTER
    if segmenter == "gigaam_vad":
        try:
            segments = gigaam_vad_segments(audio_path, device=device)
        except Exception as exc:  # noqa: BLE001 - any front-end failure falls back
            # One bounded line: a strict-load failure lists every missing key (~10 KB)
            logger.warning(
                "GigaAM VAD segmentation failed (%s: %s); falling back to the silence splitter",
                type(exc).__name__,
                " ".join(str(exc).split())[:300],
            )
        else:
            if segments:
                return segments
            # No failure, but no speech either: audio the neural VAD scores below 0.5
            # everywhere must not silently produce an empty transcript.
            logger.warning(
                "GigaAM VAD found no speech in %s; falling back to the silence splitter",
                Path(audio_path).name,
            )
            try:
                return audio_processor.split_by_silence(audio_path)
            except Exception as exc:  # noqa: BLE001 - the front end must not fail diarization
                # Digital silence: the level splitter divides by zero (as on master, where
                # the request fails) — here it means "nothing to transcribe" instead.
                logger.warning(
                    "Silence splitter failed too (%s: %s); no speech segments",
                    type(exc).__name__,
                    " ".join(str(exc).split())[:300],
                )
                return []
    elif segmenter != "silence":
        logger.warning(
            "Unknown DIARIZATION_HYBRID_SEGMENTER=%r; using the silence splitter", segmenter
        )
    return audio_processor.split_by_silence(audio_path)
