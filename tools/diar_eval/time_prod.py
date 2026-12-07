"""Wall-clock timing of the production hybrid-diarization path on CPU.

Stages: VAD weights load (cold), VAD inference, embedding model load (cold),
embedding + speaker-count clustering + labelling.  Run once per thread setting:

    OMP_NUM_THREADS=4 python time_prod.py --threads 4 --files a.wav b.wav
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch  # noqa: E402

from gigaam_transcriber.diarization import HybridDiarization  # noqa: E402
from gigaam_transcriber.gigaam_vad import get_vad, release_vad_cache  # noqa: E402
from gigaam_transcriber.segmentation import gigaam_vad_segments  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--intra", type=int, default=0, help="torch.set_num_interop_threads")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.intra:
        torch.set_num_interop_threads(args.intra)
    files = [Path(f) for f in args.files]
    import torchaudio  # noqa: PLC0415

    durations = {
        f: torchaudio.info(str(f)).num_frames / torchaudio.info(str(f)).sample_rate for f in files
    }

    # cold VAD load
    t0 = time.perf_counter()
    get_vad(device="cpu")
    vad_load = time.perf_counter() - t0
    vad_times = {}
    for f in files:
        t0 = time.perf_counter()
        segments = gigaam_vad_segments(f, device="cpu")
        vad_times[f] = (time.perf_counter() - t0, len(segments), sum(e - s for s, e in segments))
    release_vad_cache()

    # embedding model: cold load on the first call, then warm timing per file
    diar = HybridDiarization(hf_token="test-token", device="cpu")
    emb_times = {}
    first = True
    for f in files:
        segments = gigaam_vad_segments(f, device="cpu")
        t0 = time.perf_counter()
        result = diar.diarize(f, segments, None)
        dt = time.perf_counter() - t0
        emb_times[f] = (dt, len(segments), len({r.speaker for r in result}), first)
        first = False

    print(f"threads={args.threads} interop={args.intra} vad_load_cold_s={vad_load:.2f}")
    for f in files:
        vt, nseg, speech_s = vad_times[f]
        et, nseg2, k, was_first = emb_times[f]
        d = durations[f]
        print(
            f"{f.name:34s} audio_s={d:7.1f} vad_s={vt:6.2f} (RTF {vt / d:.4f}) nseg={nseg:4d} "
            f"speech_s={speech_s:7.1f} embed+cluster_s={et:6.2f} (RTF {et / d:.4f}) k_hat={k}"
            f"{' [incl. model load]' if was_first else ''}"
        )
    total = sum(vad_times[f][0] + emb_times[f][0] for f in files)
    print(
        f"total_s={total:.2f} total_audio_s={sum(durations.values()):.1f} RTF={total / sum(durations.values()):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
