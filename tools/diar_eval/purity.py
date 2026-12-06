"""Cluster purity at ideal phrase boundaries: the ceiling of the embedding + clustering stage.

    python purity.py --root <diar_eval dir> --cache emb.pkl [--splits ami_manual]

The reference turns of every file are clustered with the true number of speakers
(``oracleK`` of ``diar_eval.py score``), so the phrase boundaries are exact and only
the speaker assignment can be wrong.  A cluster's purity is the share of its phrase
time covered by the turns of its dominant reference speaker; a moment covered by two
turns of one speaker counts once, so purity never exceeds 100 %.  Clusters are listed
by order of first appearance, then by total time.

Printed next to each cluster is the purity of its dominant speaker's own set of
phrases (every phrase dominated, by covered time, by that speaker) - the reference
level of the metric.  It is below 100 % because phrase padding and pauses inside a
phrase are covered by nobody's turn.
"""

import argparse
import bisect
import os
import pickle
import sys
from collections import defaultdict
from collections.abc import Sequence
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

Span = tuple[float, float]
Turn = tuple[float, float, str]


def merged_turns(reference: Sequence[Turn]) -> dict[str, tuple[list[float], list[Span]]]:
    """``{speaker: (starts, turns)}``: the speaker's reference turns as sorted, disjoint spans."""
    by_speaker: dict[str, list[Span]] = defaultdict(list)
    for start, end, speaker in reference:
        by_speaker[speaker].append((start, end))
    result = {}
    for speaker in sorted(by_speaker):
        spans: list[list[float]] = []
        for start, end in sorted(by_speaker[speaker]):
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], end)
            else:
                spans.append([start, end])
        turns = [(start, end) for start, end in spans]
        result[speaker] = ([start for start, _ in turns], turns)
    return result


def covered_seconds(
    start: float, end: float, starts: Sequence[float], turns: Sequence[Span]
) -> float:
    """Length of the intersection of ``[start, end]`` with the union of disjoint ``turns``."""
    total = 0.0
    cursor = start
    first = max(bisect.bisect_right(starts, start) - 1, 0)
    for index in range(first, len(turns)):
        turn_start, turn_end = turns[index]
        if turn_start >= end:
            break
        right = min(end, turn_end)
        if right > cursor:
            total += right - max(cursor, turn_start)
            cursor = right
    return total


def coverage_by_speaker(
    segments: Sequence[Span], reference: Sequence[Turn]
) -> dict[str, list[float]]:
    """``{speaker: seconds of every phrase that lie inside that speaker's turns}``."""
    return {
        speaker: [covered_seconds(start, end, starts, turns) for start, end in segments]
        for speaker, (starts, turns) in merged_turns(reference).items()
    }


def purity_and_dominant(
    covered: dict[str, list[float]],
    labels: Sequence[int],
    phrase_lengths: Sequence[float],
) -> tuple[dict[int, float], dict[int, str]]:
    """``({cluster: purity}, {cluster: dominant speaker})``; dominant = most covered time."""
    phrase_time: dict[int, float] = defaultdict(float)
    credit: dict[tuple[int, str], float] = defaultdict(float)
    speakers = sorted(covered)
    for index, (label, length) in enumerate(zip(labels, phrase_lengths, strict=False)):
        phrase_time[label] += length
        for speaker in speakers:
            credit[(label, speaker)] += covered[speaker][index]
    dominant: dict[int, str] = {}
    purity: dict[int, float] = {}
    for cluster in phrase_time:
        if phrase_time[cluster] <= 0 or not speakers:
            continue
        speaker = max(speakers, key=lambda name: credit[(cluster, name)])
        dominant[cluster] = speaker
        purity[cluster] = credit[(cluster, speaker)] / phrase_time[cluster]
    return purity, dominant


def cluster_purity(
    segments: Sequence[Span],
    labels: Sequence[int],
    reference: Sequence[Turn],
) -> dict[int, float]:
    """``{cluster: purity}``: the dominant speaker's share of the cluster's phrase time."""
    covered = coverage_by_speaker(segments, reference)
    lengths = [end - start for start, end in segments]
    return purity_and_dominant(covered, labels, lengths)[0]


def own_phrase_purity(
    covered: dict[str, list[float]],
    phrase_lengths: Sequence[float],
    dominant: dict[int, str],
) -> dict[int, float]:
    """Per cluster: the purity of its dominant speaker's own phrases (the reference level).

    A phrase belongs to the speaker whose turns cover most of it; a phrase covered by
    nobody belongs to no reference cluster.
    """
    own_time: dict[str, float] = defaultdict(float)
    own_credit: dict[str, float] = defaultdict(float)
    speakers = sorted(covered)
    for index, length in enumerate(phrase_lengths):
        if not speakers:
            break
        speaker = max(speakers, key=lambda name: covered[name][index])
        if covered[speaker][index] <= 0:
            continue
        own_time[speaker] += length
        own_credit[speaker] += covered[speaker][index]
    return {
        cluster: own_credit[speaker] / own_time[speaker]
        for cluster, speaker in dominant.items()
        if own_time[speaker] > 0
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
        lengths = [end - start for start, end in segments]
        k_true = int(row["n_speakers"])
        labels = renumber_by_first_appearance(agglomerative_labels(embeddings, k_true))
        full = label_like_production(segments, record_index, labels)
        covered = coverage_by_speaker(segments, reference)
        purity, dominant = purity_and_dominant(covered, full, lengths)
        own = own_phrase_purity(covered, lengths, dominant)
        seconds: dict[int, float] = defaultdict(float)
        for label, length in zip(full, lengths, strict=False):
            seconds[label] += length
        by_time = sorted(purity, key=lambda cluster: -seconds[cluster])
        first_seen = [c for c in dict.fromkeys(full) if c in purity]
        mean_own = sum(own[c] for c in purity if c in own) / len(purity)
        print(
            f"{file_id} (k_true={k_true}, clusters={len(purity)})\n"
            "  by first appearance: "
            + " / ".join(f"{100 * purity[c]:.0f} %" for c in first_seen)
            + "\n  speaker's own phrases: "
            + " / ".join(f"{100 * own[c]:.0f} %" if c in own else "-" for c in first_seen)
            + "\n  by time: "
            + " / ".join(f"{100 * purity[c]:.0f} %" for c in by_time)
            + "\n  mean purity: "
            + f"{100 * sum(purity.values()) / len(purity):.0f} % (own phrases {100 * mean_own:.0f} %)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
