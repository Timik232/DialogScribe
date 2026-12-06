"""Parity check: plain-torch GigaAM VAD vs the upstream ``gigaam`` package.

Needs the upstream package (``pip install gigaam``) and its cached model
(``~/.cache/gigaam/vad.ckpt``); run outside the service image::

    python tools/gigaam_vad_parity.py <audio.wav> [<weights.pt>]

Prints the max absolute difference of the per-step speech probabilities and of
the speech intervals for several (threshold, min_silence) settings.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "gigaam_transcriber" / "gigaam_vad.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("gigaam_vad_standalone", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(audio_path: Path, weights: Path | None) -> int:
    from gigaam import vad_utils as upstream

    vad = _load_module()
    checkpoint = weights or vad.DEFAULT_CHECKPOINT
    audio = upstream.load_audio(str(audio_path), sample_rate=vad.SAMPLE_RATE)
    model = upstream.get_vad_model(torch.device("cpu"))
    reference = model.speech_probs(audio, batch_size=32).float()

    ours = vad.GigaAMVAD(checkpoint, device="cpu")
    torch.set_num_threads(2)
    probs = ours.speech_probs(audio)
    print(
        f"audio={audio_path} samples={audio.numel()} steps: upstream={reference.numel()} "
        f"ours={probs.numel()}"
    )
    if reference.numel() != probs.numel():
        print("FAIL: step count differs")
        return 1
    diff = (reference - probs).abs()
    print(f"max|dprob|={diff.max():.3e} mean|dprob|={diff.mean():.3e}")
    total = audio.numel() / vad.SAMPLE_RATE
    worst = 0
    for threshold, neg, min_speech, min_silence in [
        (0.5, 0.35, 0.1, 0.5),
        (0.5, 0.35, 0.25, 0.5),
        (0.5, 0.35, 0.25, 0.3),
        (0.5, 0.35, 0.25, 0.7),
        (0.4, 0.3, 0.25, 0.5),
        (0.6, 0.4, 0.25, 0.5),
    ]:
        expected = [
            (float(start), float(end))
            for start, end in upstream.speech_timestamps(
                reference, model.step_sec, total, threshold, neg, min_speech, min_silence
            )
        ]
        got = vad.speech_timestamps(
            probs.tolist(),
            duration_seconds=total,
            threshold=threshold,
            neg_threshold=neg,
            min_speech_seconds=min_speech,
            min_silence_seconds=min_silence,
        )
        same = len(expected) == len(got) and all(
            abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
            for a, b in zip(expected, got, strict=False)
        )
        worst = max(worst, abs(len(expected) - len(got)))
        print(
            f"thr={threshold} neg={neg} min_speech={min_speech} min_silence={min_silence}: "
            f"upstream={len(expected)} ours={len(got)} {'SAME' if same else 'DIFF'}"
        )
    return 0 if diff.max() < 1e-4 and worst == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        sys.exit(1)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None))
