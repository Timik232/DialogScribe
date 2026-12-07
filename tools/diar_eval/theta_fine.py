"""Fine threshold sweep around the calibrated point (mc = 5 s, reliable >= 2 s).

Scores every file of the requested splits for several cosine thresholds on the cached
embeddings and prints DER / count accuracy per (segmenter, threshold, split).
"""

from __future__ import annotations

import argparse
import collections
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diar_eval as harness  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--segmenters", default="vad300,vad500,vad500p30")
    parser.add_argument("--thetas", default="0.60,0.62,0.65,0.68,0.70,0.72,0.75,0.80")
    args = parser.parse_args()
    root = Path(args.root)
    rows = {
        row["id"]: row
        for row in harness.read_manifest(root)
        if row["split"] in args.splits.split(",")
    }
    data = pickle.loads((root / Path(args.cache).name).read_bytes())
    segmenters = args.segmenters.split(",")
    thetas = [float(t) for t in args.thetas.split(",")]
    agg: dict[tuple[str, float, str], list] = collections.defaultdict(list)
    for (file_id, segmenter), entry in sorted(data.items()):
        row = rows.get(file_id)
        if row is None or segmenter not in segmenters or len(entry.get("embeddings", [])) == 0:
            continue
        reference = harness.read_rttm(row["abs_rttm"])
        duration = row["duration_s"]
        segments = [tuple(s) for s in entry["segments"]]
        record_index = entry.get("record_index", [])
        embeddings = np.asarray(entry["embeddings"])
        durations = np.array([segments[i][1] - segments[i][0] for i in record_index])
        for theta in thetas:
            k_hat, _ = harness.estimate_speaker_count(
                embeddings, durations, method="threshold", threshold=theta, min_cluster_seconds=5.0
            )
            labels = harness.assign_speakers(
                embeddings, durations, k_hat, reliable=durations >= 2.0
            )
            full = harness.label_like_production(segments, record_index, labels)
            hypothesis = [
                (s, e, f"c{label}") for (s, e), label in zip(segments, full, strict=False)
            ]
            rec = harness.der(reference, hypothesis, duration)
            k_full = len(set(full))
            agg[(segmenter, theta, row["split"])].append(
                (rec["der"], k_full - int(row["n_speakers"]), rec["conf"])
            )
    print("segmenter  theta  split      files   DER%  conf%  cnt_acc%  dK   under over")
    for (segmenter, theta, split), values in sorted(
        agg.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])
    ):
        n = len(values)
        print(
            f"{segmenter:9s}  {theta:.2f}  {split:9s}  {n:4d}  {100 * sum(v[0] for v in values) / n:5.2f}  "
            f"{100 * sum(v[2] for v in values) / n:5.2f}  "
            f"{100 * sum(1 for v in values if v[1] == 0) / n:6.0f}  {sum(abs(v[1]) for v in values) / n:.2f}  "
            f"{sum(1 for v in values if v[1] < 0):4d} {sum(1 for v in values if v[1] > 0):3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
