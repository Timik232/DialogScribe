"""Speaker-count robustness on long real meetings (cached embeddings, no re-embedding).

Compares stop-rule variants of the threshold estimator on the requested splits and
prints count accuracy plus DER inside the reference span (``*_uem``).

    python count_exp.py --root $D --splits dev,test,ami_manual --segmenter vad500
"""

from __future__ import annotations

import argparse
import collections
import pickle
import sys
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diar_eval as harness  # noqa: E402

from gigaam_transcriber.speaker_count import (  # noqa: E402
    _merge_small_clusters,
    _row_normalize,
    estimate_speaker_count,
)


def _mean_record(values: list, n: int, key: str) -> float:
    return 100 * sum(v[0][key] for v in values) / n


THETA = 0.70
MC = 5.0
RELIABLE = 2.0


def two_stage(unit: np.ndarray, weights: np.ndarray, fine: float, coarse: float, mc: float) -> int:
    """AHC into many fine clusters, then AHC over their duration-weighted centroids."""
    if len(unit) < 2:
        return 1
    fine_labels = (
        AgglomerativeClustering(
            n_clusters=None, distance_threshold=fine, metric="cosine", linkage="average"
        )
        .fit_predict(unit)
        .astype(int)
    )
    n_fine = int(fine_labels.max()) + 1
    if n_fine < 2:
        return 1
    speech = np.zeros(n_fine)
    np.add.at(speech, fine_labels, weights)
    centroids = np.zeros((n_fine, unit.shape[1]))
    for cluster in range(n_fine):
        mask = fine_labels == cluster
        centroids[cluster] = (unit[mask] * weights[mask, None]).sum(axis=0) / weights[mask].sum()
    centroids = _row_normalize(centroids)
    coarse_labels = (
        AgglomerativeClustering(
            n_clusters=None, distance_threshold=coarse, metric="cosine", linkage="average"
        )
        .fit_predict(centroids)
        .astype(int)
    )
    merged = _merge_small_clusters(coarse_labels, centroids, speech, mc)
    return int(merged.max()) + 1


def variants(embeddings: np.ndarray, durations: np.ndarray):
    """Yield (name, k_hat, labels-for-records)."""
    mask = durations >= RELIABLE
    reliable = embeddings[mask]
    reliable_durations = durations[mask]
    speech = float(durations.sum())
    plans = [
        ("cal mc5", MC),
        ("cal mc=max(5,2%)", max(MC, 0.02 * speech)),
        ("cal mc=max(5,5%)", max(MC, 0.05 * speech)),
    ]
    for name, mc in plans:
        k_hat, _ = estimate_speaker_count(
            reliable, reliable_durations, threshold=THETA, min_cluster_seconds=mc
        )
        yield name, k_hat, harness.assign_speakers(embeddings, durations, k_hat, reliable=mask)
    strict = durations >= 3.0
    if strict.sum() >= 2:
        k_hat, _ = estimate_speaker_count(
            embeddings[strict], durations[strict], threshold=THETA, min_cluster_seconds=MC
        )
        yield (
            "cal reliable>=3s",
            k_hat,
            harness.assign_speakers(embeddings, durations, k_hat, reliable=mask),
        )
    unit = _row_normalize(np.asarray(reliable, dtype=np.float64))
    for fine, coarse in ((0.55, 0.70), (0.55, 0.80), (0.60, 0.75)):
        k_hat = two_stage(unit, reliable_durations, fine, coarse, MC)
        yield (
            f"two-stage f{fine:.2f}/c{coarse:.2f}",
            k_hat,
            harness.assign_speakers(embeddings, durations, k_hat, reliable=mask),
        )
    yield "oracleK", None, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--splits", default="dev,test,ami_manual")
    parser.add_argument("--segmenter", default="vad500")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    rows = {row["id"]: row for row in harness.read_manifest(root)}
    caches = {
        "dev": root / "embeddings_dev.pkl",
        "test": root / "embeddings_test.pkl",
        "ami_manual": root / "embeddings_test.pkl",
    }
    data = {}
    for split in args.splits.split(","):
        path = caches[split]
        if path.exists():
            data.update(pickle.loads(path.read_bytes()))
    agg: dict[tuple[str, str], list] = collections.defaultdict(list)
    for (file_id, segmenter), entry in sorted(data.items()):
        row = rows.get(file_id)
        if row is None or row["split"] not in args.splits.split(",") or segmenter != args.segmenter:
            continue
        if len(entry.get("embeddings", [])) < 2:
            continue
        reference = harness.read_rttm(row["abs_rttm"])
        segments = [tuple(s) for s in entry["segments"]]
        record_index = entry["record_index"]
        embeddings = np.asarray(entry["embeddings"])
        durations = np.array([segments[i][1] - segments[i][0] for i in record_index])
        k_true = int(row["n_speakers"])
        line = f"{row['split']:10s} {file_id[:14]:14s} k={k_true}"
        for name, k_hat, labels in variants(embeddings, durations):
            if labels is None:
                k_hat = k_true
                labels = harness.assign_speakers(
                    embeddings, durations, k_true, reliable=durations >= RELIABLE
                )
            full = harness.label_like_production(segments, record_index, labels)
            hypothesis = [
                (s, e, f"c{label}") for (s, e), label in zip(segments, full, strict=False)
            ]
            rec = harness.der(reference, hypothesis, row["duration_s"])
            agg[(row["split"], name)].append((rec, k_hat - k_true, k_hat))
            line += f" | {name}: K={k_hat} derU={100 * rec['der_uem']:5.1f}"
        if args.detail:
            print(line)
    print(
        "\nsplit       variant               files  DER_uem%  miss   fa   conf  cnt%  under over  meanK-err"
    )
    for (split, name), values in sorted(agg.items()):
        n = len(values)
        mean = partial(_mean_record, values, n)
        print(
            f"{split:10s} {name:20s} {n:5d}  {mean('der_uem'):8.2f}  {mean('miss_uem'):5.2f} {mean('fa_uem'):5.2f} "
            f"{mean('conf_uem'):5.2f}  {100 * sum(1 for v in values if v[1] == 0) / n:4.0f}  "
            f"{sum(1 for v in values if v[1] < 0):4d} {sum(1 for v in values if v[1] > 0):4d}  {sum(v[1] for v in values) / n:+.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
