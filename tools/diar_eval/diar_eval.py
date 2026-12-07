#!/usr/bin/env python3
"""Diarization quality measurement: segmenter x speaker-count strategy on a labelled set.

Stage 1 (``embed``):  for every file and segmenter, cut the recording into speech
segments and embed them with the production ECAPA model (``HybridDiarization._embed_segments``).
Results are cached so stage 2 can sweep the clustering strategies cheaply.

Stage 2 (``score``):  apply each speaker-count strategy to the cached embeddings,
label short segments like production does (nearest labelled neighbour in time) and
compute DER / speaker-count errors on a 10 ms grid.

    python diar_eval.py embed --root <diar_eval dir> --cache emb.pkl [--splits dev,test,ami]
    python diar_eval.py score --root <diar_eval dir> --cache emb.pkl --out results.jsonl

Environment: ``DS_REPO`` points at the DialogScribe checkout (default: the checkout this
file lives in).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "8")

DS_REPO = Path(os.environ.get("DS_REPO", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(DS_REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from gigaam_transcriber import diarization as dz  # noqa: E402
from gigaam_transcriber.audio_processor import AudioProcessor  # noqa: E402
from gigaam_transcriber.diarization import HybridDiarization  # noqa: E402
from gigaam_transcriber.segmentation import gigaam_vad_segments  # noqa: E402
from gigaam_transcriber.speaker_count import (  # noqa: E402
    agglomerative_labels,
    assign_speakers,
    estimate_speaker_count,
    renumber_by_first_appearance,
)

FRAME = 0.01
Segment = tuple[float, float, str]

SEGMENTERS: dict[str, dict] = {
    "silence": {},  # production pydub splitter, as is
    "vad300": {"min_silence_seconds": 0.3},
    "vad500": {"min_silence_seconds": 0.5},
    "vad700": {"min_silence_seconds": 0.7},
    # long VAD segments straddle turn changes and pollute the embeddings; the
    # capped variants cut every segment at ``max_segment_seconds``
    "vad300c3": {"min_silence_seconds": 0.3, "max_segment_seconds": 3.0},
    "vad500c3": {"min_silence_seconds": 0.5, "max_segment_seconds": 3.0},
    "vad500c5": {"min_silence_seconds": 0.5, "max_segment_seconds": 5.0},
    "vad700c3": {"min_silence_seconds": 0.7, "max_segment_seconds": 3.0},
    # onset/offset lag of the VAD: a wider pad trades miss for false alarm
    "vad500p20": {"min_silence_seconds": 0.5, "pad_seconds": 0.2},
    "vad500p30": {"min_silence_seconds": 0.5, "pad_seconds": 0.3},
    "vad500p40": {"min_silence_seconds": 0.5, "pad_seconds": 0.4},
    # real meetings: 5 s phrases carry less crosstalk into the embedding than 15 s ones
    "vad500p30c5": {"min_silence_seconds": 0.5, "pad_seconds": 0.3, "max_segment_seconds": 5.0},
}


def read_rttm(path: Path) -> list[Segment]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("SPEAKER"):
            continue
        parts = line.split()
        rows.append((float(parts[3]), float(parts[3]) + float(parts[4]), parts[7]))
    return rows


def read_manifest(root: Path) -> list[dict]:
    rows = []
    for rel in ("sim/manifest.jsonl", "ami/manifest.jsonl", "ami/manual/manifest.jsonl"):
        path = root / rel
        if path.exists():
            rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        row["abs_path"] = root / row["path"]
        row["abs_rttm"] = root / row["rttm"]
    return rows


def load_wave(path: Path) -> torch.Tensor:
    wave, sr = torchaudio.load(str(path))
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    assert sr == 16000, sr
    return wave


# --------------------------------------------------------------------------- stage 1
def union_speech(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(segments):
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def stage_embed(root: Path, cache: Path, splits: list[str], only: list[str]) -> None:
    rows = [row for row in read_manifest(root) if row["split"] in splits]
    processor = AudioProcessor()
    hybrid = HybridDiarization(device="cpu")
    hybrid._embed_segments(
        [(0.0, 1.0)], load_wave(rows[0]["abs_path"])
    ) if rows else None  # warm-up: loads ECAPA
    results: dict[tuple[str, str], dict] = {}
    if cache.exists():
        results = pickle.loads(cache.read_bytes())
    for number, row in enumerate(rows, 1):
        wave = load_wave(row["abs_path"])
        reference = read_rttm(row["abs_rttm"])
        oracle = union_speech([(s, e) for s, e, _ in reference])
        oracle = dz.postprocess_segments(oracle, duration=row["duration_s"]) if False else oracle
        # oracle segmentation: union of reference speech, capped at 15 s like the other front ends
        capped: list[tuple[float, float]] = []
        for start, end in oracle:
            cursor = start
            while end - cursor > 15.0:
                capped.append((cursor, cursor + 15.0))
                cursor += 15.0
            capped.append((cursor, end))
        variants: dict[str, list[tuple[float, float]]] = {"oracle": capped}
        for name, params in SEGMENTERS.items():
            if only and name not in only:
                continue
            if name == "silence":
                started = time.perf_counter()
                variants[name] = [
                    tuple(seg) for seg in processor.split_by_silence(str(row["abs_path"]))
                ]
            else:
                started = time.perf_counter()
                variants[name] = gigaam_vad_segments(row["abs_path"], **params)
            results[(row["id"], name)] = {
                **results.get((row["id"], name), {}),
                "segments_time": time.perf_counter() - started,
            }
        for name in list(variants):
            key = (row["id"], name)
            if only and name not in only:
                continue  # selective run: keep the cached embeddings of the other segmenters
            segments = [tuple(map(float, seg)) for seg in variants[name]]
            if len(segments) < 2:
                results[key] = {**results.get(key, {}), "segments": segments, "records": []}
                continue
            started = time.perf_counter()
            records = hybrid._embed_segments(segments, wave)
            embs = np.array([r[2] for r in records]) if records else np.zeros((0, 192))
            results[key] = {
                **results.get(key, {}),
                "segments": segments,
                "embeddings": embs,
                "record_index": [int(r[0]) for r in records],
                "embed_time": time.perf_counter() - started,
            }
            print(
                f"[{number}/{len(rows)}] {row['id']} {name}: segments={len(segments)} "
                f"embedded={len(records)} embed_time={results[key]['embed_time']:.1f}s",
                flush=True,
            )
        cache.write_bytes(pickle.dumps(results))
    print(f"cache -> {cache} ({len(results)} entries)")


# --------------------------------------------------------------------------- stage 2
def label_like_production(segments, record_index, labels) -> list[int]:
    """Short segments without an embedding inherit the nearest labelled neighbour in time."""
    labelled = {int(index): int(label) for index, label in zip(record_index, labels, strict=False)}
    out = []
    for index, (start, end) in enumerate(segments):
        if index in labelled:
            out.append(labelled[index])
            continue
        best, best_distance = None, None
        for other in labelled:
            s, e = segments[other]
            distance = max(0.0, s - end, start - e)
            if (
                best_distance is None
                or distance < best_distance
                or (distance == best_distance and other < best)
            ):
                best, best_distance = other, distance
        out.append(labelled[best] if best is not None else 0)
    return out


def speaker_matrix(rows: list[Segment], duration: float, labels: list[str]) -> np.ndarray:
    frames = int(round(duration / FRAME)) + 1
    matrix = np.zeros((len(labels), frames), dtype=bool)
    index = {label: i for i, label in enumerate(labels)}
    for start, end, label in rows:
        matrix[index[label], int(start / FRAME + 0.5) : int(end / FRAME + 0.5)] = True
    return matrix


def _error_rates(ref_matrix: np.ndarray, hyp_matrix: np.ndarray) -> dict:
    any_ref, any_hyp = ref_matrix.any(axis=0), hyp_matrix.any(axis=0)
    total = float(ref_matrix.sum())
    if total == 0:
        return {"der": 0.0, "miss": 0.0, "fa": 0.0, "conf": 0.0, "ref_s": 0.0}
    covered = float((ref_matrix & any_hyp[None, :]).sum())
    matched = 0.0
    if len(hyp_matrix):
        overlap = ref_matrix.astype(np.int64) @ hyp_matrix.astype(np.int64).T
        rows_idx, cols_idx = linear_sum_assignment(-overlap)
        matched = float(overlap[rows_idx, cols_idx].sum())
    miss = (total - covered) / total
    fa_rate = (float((hyp_matrix & ~any_ref[None, :]).sum()) / total) if len(hyp_matrix) else 0.0
    conf = (covered - matched) / total
    return {
        "der": miss + fa_rate + conf,
        "miss": miss,
        "fa": fa_rate,
        "conf": conf,
        "ref_s": total * FRAME,
    }


def der(
    reference: list[Segment], hypothesis: list[Segment], duration: float, collar: float = 0.0
) -> dict:
    """DER on a 10 ms grid.

    The ``*_uem`` fields score only the span from the first to the last reference
    segment (the usual AMI convention): an untranscribed head/tail of a recording
    would otherwise be counted as false alarm.
    """
    ref_labels = sorted({r[2] for r in reference})
    hyp_labels = sorted({h[2] for h in hypothesis})
    ref_matrix = speaker_matrix(reference, duration, ref_labels)
    hyp_matrix = (
        speaker_matrix(hypothesis, duration, hyp_labels)
        if hyp_labels
        else np.zeros((0, ref_matrix.shape[1]), bool)
    )
    frames = ref_matrix.shape[1]
    if collar > 0:
        keep = np.ones(frames, dtype=bool)
        width = int(collar / FRAME)
        for start, end, _ in reference:
            keep[max(0, int(start / FRAME) - width) : int(start / FRAME) + width] = False
            keep[max(0, int(end / FRAME) - width) : int(end / FRAME) + width] = False
        ref_matrix, hyp_matrix = ref_matrix[:, keep], hyp_matrix[:, keep]
    out = _error_rates(ref_matrix, hyp_matrix)
    if reference:
        low = int(min(r[0] for r in reference) / FRAME + 0.5)
        high = int(max(r[1] for r in reference) / FRAME + 0.5)
        out.update(
            {
                f"{k}_uem": v
                for k, v in _error_rates(ref_matrix[:, low:high], hyp_matrix[:, low:high]).items()
            }
        )
    return out


def vad_errors(
    reference: list[Segment], segments: list[tuple[float, float]], duration: float
) -> dict:
    """Speech detection quality of a segmenter alone (union of reference speech)."""
    ref_union = union_speech([(s, e) for s, e, _ in reference])
    hyp = union_speech(segments)
    fake_ref = [(s, e, "spk") for s, e in ref_union]
    fake_hyp = [(s, e, "h") for s, e in hyp]
    if not fake_hyp:
        return {"vad_miss": 1.0, "vad_fa": 0.0}
    return {
        "vad_miss": der(fake_ref, fake_hyp, duration)["miss"],
        "vad_fa": der(fake_ref, fake_hyp, duration)["fa"],
    }


def strategies(embeddings, durations, k_true: int, grid: bool = False):
    """Yield (strategy name, labels-for-records)."""
    n = len(embeddings)
    if n == 0:
        return
    yield "fixed2", renumber_by_first_appearance(agglomerative_labels(embeddings, 2))
    yield "oracleK", renumber_by_first_appearance(agglomerative_labels(embeddings, k_true))
    reliable = durations >= 1.0
    yield "oracleK+reliable", assign_speakers(embeddings, durations, k_true, reliable=reliable)
    for theta in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        k_hat, labels = estimate_speaker_count(
            embeddings,
            durations,
            method="threshold",
            threshold=theta,
            max_speakers=8,
            min_cluster_seconds=2.0,
        )
        labels = assign_speakers(embeddings, durations, k_hat, reliable=reliable)
        yield f"thr@{theta:.2f}", labels
    k_hat, _ = estimate_speaker_count(
        embeddings, durations, method="eigengap", min_cluster_seconds=2.0
    )
    yield "eigengap", assign_speakers(embeddings, durations, k_hat, reliable=reliable)
    # candidate production default, chosen on the dev split (see the design doc). Mirrors
    # HybridDiarization.diarize(): the count is estimated on the reliable phrases only.
    mask = durations >= 2.0
    count_embeddings, count_durations = (
        (embeddings[mask], durations[mask]) if mask.sum() >= 2 else (embeddings, durations)
    )
    k_hat, _ = estimate_speaker_count(
        count_embeddings,
        count_durations,
        method="threshold",
        threshold=0.7,
        min_cluster_seconds=5.0,
        max_speakers=8,
    )
    yield (
        "cal@0.70/mc5/rs2",
        assign_speakers(embeddings, durations, k_hat, reliable=mask),
    )
    # same stop rule, but the count is estimated on every phrase including the short ones
    k_hat, _ = estimate_speaker_count(
        embeddings,
        durations,
        method="threshold",
        threshold=0.7,
        min_cluster_seconds=5.0,
        max_speakers=8,
    )
    yield (
        "cal-all@0.70/mc5/rs2",
        assign_speakers(embeddings, durations, k_hat, reliable=mask),
    )
    for min_cluster in (0.0, 5.0, 10.0):
        k_hat, _ = estimate_speaker_count(
            embeddings,
            durations,
            method="threshold",
            threshold=0.6,
            min_cluster_seconds=min_cluster,
        )
        yield (
            f"thr@0.60/mc{min_cluster:.0f}",
            assign_speakers(
                embeddings, durations, k_hat, reliable=reliable, min_cluster_seconds=0.0
            ),
        )
    for min_seg in (0.0, 2.0):
        mask = durations >= min_seg
        k_hat, _ = estimate_speaker_count(embeddings, durations, method="threshold", threshold=0.6)
        yield (
            f"thr@0.60/rs{min_seg:.0f}",
            assign_speakers(embeddings, durations, k_hat, reliable=mask),
        )
    if not grid:
        return
    # calibration grid: stop distance x minimum cluster speech x reliable-segment length
    for theta in (0.6, 0.7, 0.75, 0.8):
        for min_cluster in (2.0, 5.0, 10.0):
            k_hat, _ = estimate_speaker_count(
                embeddings,
                durations,
                method="threshold",
                threshold=theta,
                min_cluster_seconds=min_cluster,
            )
            for min_seg in (1.0, 2.0, 3.0):
                yield (
                    f"g@{theta:.2f}/mc{min_cluster:.0f}/rs{min_seg:.0f}",
                    assign_speakers(embeddings, durations, k_hat, reliable=durations >= min_seg),
                )


def stage_score(root: Path, cache: Path, out: Path, splits: list[str], grid: bool = False) -> None:
    rows = {row["id"]: row for row in read_manifest(root) if row["split"] in splits}
    data = pickle.loads(cache.read_bytes())
    seen: dict[tuple[str, str, str], dict] = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                seen[(rec["id"], rec["segmenter"], rec["strategy"])] = rec
    written = 0
    for (file_id, segmenter), entry in sorted(data.items()):
        row = rows.get(file_id)
        if row is None or segmenter == "oracle" and "segments" not in entry:
            continue
        reference = read_rttm(row["abs_rttm"])
        duration = row["duration_s"]
        segments = [tuple(s) for s in entry["segments"]]
        record_index = entry.get("record_index", [])
        embeddings = np.asarray(entry.get("embeddings", []))
        durations = np.array([segments[i][1] - segments[i][0] for i in record_index])
        base = {
            "id": file_id,
            "split": row["split"],
            "condition": row["condition"],
            "n_true": int(row["n_speakers"]),
            "segmenter": segmenter,
            "n_segments": len(segments),
            "embed_time": entry.get("embed_time", 0.0),
            "segments_time": entry.get("segments_time", 0.0),
        }
        if segmenter != "oracle":
            base.update(vad_errors(reference, segments, duration))
        if len(embeddings) == 0:
            hypothesis = [(s, e, "c0") for s, e in segments]
            rec = {
                **base,
                "strategy": "none",
                "k_hat": 0,
                "count_err": -int(row["n_speakers"]),
                **der(reference, hypothesis, duration),
            }
            rec["der_collar"] = der(reference, hypothesis, duration, collar=0.25)["der"]
            seen[(file_id, segmenter, "none")] = rec
            continue
        for name, labels in strategies(embeddings, durations, int(row["n_speakers"]), grid=grid):
            full = label_like_production(segments, record_index, labels)
            hypothesis = [
                (s, e, f"c{label}") for (s, e), label in zip(segments, full, strict=False)
            ]
            rec = {
                **base,
                "strategy": name,
                "k_hat": int(len(set(full))),
                "count_err": int(len(set(full))) - int(row["n_speakers"]),
                **der(reference, hypothesis, duration),
            }
            rec["der_collar"] = der(reference, hypothesis, duration, collar=0.25)["der"]
            seen[(file_id, segmenter, name)] = rec
            written += 1
    with out.open("w") as handle:
        for rec in seen.values():
            handle.write(json.dumps(rec) + "\n")
    print(f"scored rows -> {out} ({len(seen)} rows, {written} computed now)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=["embed", "score"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--cache", default="embeddings.pkl")
    parser.add_argument("--out", default="results.jsonl")
    parser.add_argument("--splits", default="dev,test,ami")
    parser.add_argument("--only", default="", help="comma-separated segmenters for embed")
    parser.add_argument("--grid", action="store_true", help="score: add the calibration grid")
    args = parser.parse_args()
    root = Path(args.root).expanduser()
    splits = [s for s in args.splits.split(",") if s]
    if args.stage == "embed":
        stage_embed(root, root / args.cache, splits, [s for s in args.only.split(",") if s])
    else:
        stage_score(root, root / args.cache, root / args.out, splits, grid=args.grid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
