#!/usr/bin/env python3
"""Aggregate diar_eval.py ``score`` rows into comparison tables.

Usage::

    python summarize.py results_dev.jsonl [--by n_true|condition] [--top N]

Metrics (per file, then averaged over files = macro; weighted by reference
speech time = micro):

* ``DER``      — diarisation error rate on a 10 ms grid, no collar;
* ``DER_c``    — same with a 0.25 s collar around every reference boundary;
* ``cnt_acc``  — share of files where the estimated speaker count is exact;
* ``dK``       — mean |K_hat - K_true|;
* ``miss``/``fa`` — missed / false-alarm speech (fraction of reference speech);
* ``conf``     — speaker confusion (fraction of reference speech).

``oracleK`` rows isolate the segmentation quality of a segmenter (the true
speaker count is given to the clusterer); ``fixed2`` is the legacy behaviour
(always two clusters); ``thr@*`` / ``eigengap`` are the automatic estimators.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys


def load(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def wmean(values: list[float], weights: list[float]) -> float:
    total = sum(weights)
    return (
        sum(v * w for v, w in zip(values, weights, strict=True)) / total if total else float("nan")
    )


def agg(group: list[dict]) -> dict:
    ref = [float(r["ref_s"]) for r in group]
    der = [float(r["der"]) for r in group]
    out = {
        "files": len(group),
        "DER": 100 * sum(der) / len(der),
        "DER_c": 100 * sum(float(r["der_collar"]) for r in group) / len(group),
        "DERmicro": 100 * wmean(der, ref),
        "cnt_acc": 100 * sum(1 for r in group if int(r["count_err"]) == 0) / len(group),
        "dK": sum(abs(int(r["count_err"])) for r in group) / len(group),
        "under": sum(1 for r in group if int(r["count_err"]) < 0),
        "over": sum(1 for r in group if int(r["count_err"]) > 0),
        "miss": 100 * sum(float(r["miss"]) for r in group) / len(group),
        "fa": 100 * sum(float(r["fa"]) for r in group) / len(group),
        "conf": 100 * sum(float(r["conf"]) for r in group) / len(group),
        "nseg": sum(float(r["n_segments"]) for r in group) / len(group),
        "seg_s": sum(float(r.get("segments_time") or 0.0) for r in group) / len(group),
        "emb_s": sum(float(r.get("embed_time") or 0.0) for r in group) / len(group),
    }
    return out


def table(rows: list[dict]) -> list[list[str]]:
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in rows:
        groups[(r["segmenter"], r["strategy"])].append(r)
    keys = sorted(groups, key=lambda k: (k[0], k[1]))
    head = [
        "segmenter",
        "strategy",
        "files",
        "DER%",
        "DERc%",
        "DERmic%",
        "cnt_acc%",
        "dK",
        "under",
        "over",
        "miss%",
        "fa%",
        "conf%",
        "nseg",
        "seg_s",
        "emb_s",
    ]
    out = [head]
    for key in keys:
        a = agg(groups[key])
        out.append(
            [
                key[0],
                key[1],
                str(a["files"]),
                f"{a['DER']:.2f}",
                f"{a['DER_c']:.2f}",
                f"{a['DERmicro']:.2f}",
                f"{a['cnt_acc']:.0f}",
                f"{a['dK']:.2f}",
                str(a["under"]),
                str(a["over"]),
                f"{a['miss']:.1f}",
                f"{a['fa']:.1f}",
                f"{a['conf']:.1f}",
                f"{a['nseg']:.0f}",
                f"{a['seg_s']:.2f}",
                f"{a['emb_s']:.1f}",
            ]
        )
    return out


def print_table(lines: list[list[str]]) -> None:
    width = [max(len(row[i]) for row in lines) for i in range(len(lines[0]))]
    for n, row in enumerate(lines):
        print(
            "  ".join(
                cell.rjust(width[i]) if n else cell.ljust(width[i]) for i, cell in enumerate(row)
            )
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", nargs="+")
    parser.add_argument("--by", choices=["split", "n_true", "condition", "segmenter"], default=None)
    parser.add_argument("--strategies", default="", help="comma-separated filter")
    parser.add_argument("--only", default="", help="comma-separated segmenter filter")
    args = parser.parse_args()
    rows = load(args.results)
    if args.strategies:
        wanted = {s.strip() for s in args.strategies.split(",") if s.strip()}
        rows = [r for r in rows if r["strategy"] in wanted]
    if args.only:
        wanted_seg = {s.strip() for s in args.only.split(",") if s.strip()}
        rows = [r for r in rows if r["segmenter"] in wanted_seg]
    if not rows:
        print("no rows", file=sys.stderr)
        return 2
    if args.by is None:
        print_table(table(rows))
        return 0
    values = sorted({r[args.by] for r in rows}, key=lambda v: (str(type(v)), v))
    for value in values:
        sub = [r for r in rows if r[args.by] == value]
        print(f"\n=== {args.by} = {value}  ({len({r['id'] for r in sub})} files) ===")
        print_table(table(sub))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
