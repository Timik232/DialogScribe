"""Cluster purity at ideal phrase boundaries: the ceiling of the embedding + clustering stage.

    python purity.py --root <diar_eval dir> --cache emb.pkl [--splits ami_manual]

The reference turns of every file are clustered with the true number of speakers
(``oracleK`` of ``diar_eval.py score``), so the phrase boundaries are exact and only
the speaker assignment can be wrong.  A cluster's purity is the share of its phrase
time covered by the turns of its dominant reference speaker.  Clusters are listed by
order of first appearance, then by total time.
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")

# The DialogScribe checkout this file lives in; DS_REPO overrides it.
DS_REPO = Path(os.environ.get("DS_REPO", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(DS_REPO))

import numpy as np  # noqa: E402
from diar_eval import label_like_production, read_manifest, read_rttm  # noqa: E402

from gigaam_transcriber.speaker_count import (  # noqa: E402
    agglomerative_labels,
    renumber_by_first_appearance,
)


def cluster_purity(
    segments: list[tuple[float, float]],
    labels: list[int],
    reference: list[tuple[float, float, str]],
) -> dict[int, float]:
    """``{cluster: purity}``: the dominant speaker's share of the cluster's phrase time.

    The numerator is the time the cluster's phrases overlap with that speaker's turns.
    Overlapping reference speech is credited to every active speaker, so the shares of
    all speakers of a cluster may add up to more than 100 %.
    """
    overlap_by = defaultdict(float)  # (cluster, speaker) -> speech time they share
    phrase_time: dict[int, float] = defaultdict(float)
    for (start, end), label in zip(segments, labels, strict=False):
        phrase_time[label] += end - start
        for ref_start, ref_end, speaker in reference:
            overlap = min(end, ref_end) - max(start, ref_start)
            if overlap > 0:
                overlap_by[(label, speaker)] += overlap
    dominant: dict[int, float] = defaultdict(float)
    for (label, _speaker), seconds in overlap_by.items():
        dominant[label] = max(dominant[label], seconds)
    return {
        cluster: dominant[cluster] / phrase_time[cluster]
        for cluster in phrase_time
        if phrase_time[cluster] > 0
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--splits", default="ami_manual")
    args = parser.parse_args()
    root = Path(args.root).expanduser()
    splits = [s for s in args.splits.split(",") if s]
    rows = {row["id"]: row for row in read_manifest(root) if row["split"] in splits}
    data = pickle.loads((root / args.cache).read_bytes())  # noqa: S301 - own cache file
    for (file_id, segmenter), entry in sorted(data.items()):
        row = rows.get(file_id)
        if row is None or segmenter != "oracle" or "segments" not in entry:
            continue
        reference = read_rttm(row["abs_rttm"])
        segments = [tuple(s) for s in entry["segments"]]
        record_index = entry.get("record_index", [])
        embeddings = np.asarray(entry.get("embeddings", []))
        k_true = int(row["n_speakers"])
        labels = renumber_by_first_appearance(agglomerative_labels(embeddings, k_true))
        full = label_like_production(segments, record_index, labels)
        purity = cluster_purity(segments, full, reference)
        seconds: dict[int, float] = defaultdict(float)
        for (start, end), label in zip(segments, full, strict=False):
            seconds[label] += end - start
        by_time = sorted(purity, key=lambda cluster: -seconds[cluster])
        first_seen = [c for c in dict.fromkeys(full) if c in purity]
        print(
            f"{file_id} (k_true={k_true}, clusters={len(purity)})\n"
            "  by first appearance: "
            + " / ".join(f"{100 * purity[c]:.0f} %" for c in first_seen)
            + "\n  by time: "
            + " / ".join(f"{100 * purity[c]:.0f} %" for c in by_time)
            + "\n  mean purity: "
            + f"{100 * sum(purity.values()) / len(purity):.0f} %"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
