#!/usr/bin/env python3
"""Reject new Svelte errors while keeping the inherited baseline visible."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

KNOWN_ERRORS: Counter[tuple[str, str]] = Counter()

MACHINE_ERROR = re.compile(
    r'^\d+ ERROR ("(?:[^"\\]|\\.)*") \d+:\d+ ("(?:[^"\\]|\\.)*")$'
)


def parse_errors(output: str) -> Counter[tuple[str, str]]:
    errors: Counter[tuple[str, str]] = Counter()
    for line in output.splitlines():
        match = MACHINE_ERROR.match(line)
        if match:
            path = json.loads(match.group(1))
            message = json.loads(match.group(2)).splitlines()[0]
            errors[(path, message)] += 1
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    observed = parse_errors(args.output.read_text(encoding="utf-8"))

    unexpected = observed - KNOWN_ERRORS
    if unexpected:
        for (path, message), count in sorted(unexpected.items()):
            print(f"UNEXPECTED FRONTEND ERROR ({count}): {path}: {message}")
        return 1

    for (path, message), count in sorted(observed.items()):
        print(f"KNOWN FRONTEND BASELINE ({count}): {path}: {message}")
    for (path, message), count in sorted((KNOWN_ERRORS - observed).items()):
        print(f"FRONTEND BASELINE NOW PASSES ({count}): {path}: {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
