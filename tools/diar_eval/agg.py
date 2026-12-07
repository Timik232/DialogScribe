"""Aggregate diar_eval result rows (jsonl) into a split x segmenter x strategy table.

python agg.py results.jsonl [results2.jsonl ...] [--splits test,ami] [--strategies fixed2,cal@0.70/mc5/rs2]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from functools import partial


def _mean(values: list, n: int, field: str) -> float:
    return 100 * sum(v[field] for v in values) / n


DEFAULT_STRATEGIES = (
    "fixed2,eigengap,thr@0.60,thr@0.65,thr@0.70,thr@0.75,cal@0.70/mc5/rs2,"
    "cal-all@0.70/mc5/rs2,oracleK,oracleK+reliable"
)
ORDER = [
    "silence",
    "vad300",
    "vad500",
    "vad700",
    "vad500p20",
    "vad500p30",
    "vad500p40",
    "vad500p30c5",
    "vad300c3",
    "vad500c3",
    "vad500c5",
    "vad700c3",
    "oracle",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    parser.add_argument("--splits", default="")
    parser.add_argument("--strategies", default=DEFAULT_STRATEGIES)
    parser.add_argument("--by", default="split", help="split | n_true | condition")
    parser.add_argument(
        "--uem",
        action="store_true",
        help="DER inside the span from the first to the last reference segment",
    )
    args = parser.parse_args()
    wanted = {s.strip() for s in args.strategies.split(",") if s.strip()}
    splits = {s for s in args.splits.split(",") if s}
    agg = collections.defaultdict(list)
    seen = set()
    for path in args.results:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if args.uem:  # real meetings: untranscribed head and tail stay out of the score
                    if "der_uem" not in row:
                        continue
                    row.update({key: row[key + "_uem"] for key in ("der", "miss", "fa", "conf")})
                key = (row["id"], row["segmenter"], row["strategy"])
                if key in seen:  # later files win over earlier ones
                    continue
                seen.add(key)
                if row["strategy"] in wanted and (not splits or row["split"] in splits):
                    group = row[args.by] if args.by != "split" else row["split"]
                    agg[(str(group), row["segmenter"], row["strategy"])].append(row)
    print(
        f"{'group':9s} {'segmenter':10s} {'strategy':18s} {'files':>5s} {'DER%':>6s} {'miss%':>6s} {'fa%':>6s} {'conf%':>6s} {'cnt%':>5s} {'|dK|':>5s} {'under':>5s} {'over':>5s}"
    )
    for group in sorted({k[0] for k in agg}):
        for segmenter in ORDER:
            for strategy in sorted(
                wanted, key=lambda s: DEFAULT_STRATEGIES.find(s) if s in DEFAULT_STRATEGIES else 999
            ):
                values = agg.get((group, segmenter, strategy))
                if not values:
                    continue
                n = len(values)
                mean = partial(_mean, values, n)
                cnt = 100 * sum(1 for v in values if v["count_err"] == 0) / n
                dk = sum(abs(v["count_err"]) for v in values) / n
                under = sum(1 for v in values if v["count_err"] < 0)
                over = sum(1 for v in values if v["count_err"] > 0)
                print(
                    f"{group:9s} {segmenter:10s} {strategy:18s} {n:5d} {mean('der'):6.2f} {mean('miss'):6.2f} "
                    f"{mean('fa'):6.2f} {mean('conf'):6.2f} {cnt:5.0f} {dk:5.2f} {under:5d} {over:5d}"
                )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
