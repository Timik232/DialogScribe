#!/usr/bin/env python3
"""fetch_ami_manual.py -- manual AMI speaker segments for the diarization evaluation set.

The AMI mirror serves audio but no annotations, so the first build derived a
pseudo-truth from per-channel energy (build_ami.py).  The Hugging Face dataset
``edinburghcstr/ami`` (config ``ihm``) carries the manual segments with
``speaker_id`` and word-level ``begin_time``/``end_time`` on the same meeting
time base; this script pulls them through the datasets-server ``/filter``
endpoint (audio stays behind URLs, only timings are kept) and writes

    ami/manual/<M>.segments.json   raw rows (no audio)
    ami/manual/<M>.rttm            reference RTTM, speaker = manual speaker_id
    ami/manual/manifest.jsonl      4 rows, split "ami_manual", same audio path and
                                   file id as ami/manifest.jsonl (so the embedding
                                   cache of the energy-reference run is reused)

Channel check: for every segment the RMS of the labelled microphone's channel
(``raw/ami/<M>.Headset-<k>.wav``) is compared with the other channels; the
share of segments where the own channel is the loudest is reported per meeting
(``ami/manual/channel_check.json``).
"""

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import soundfile as sf

ROOT = os.environ.get("DIAR_EVAL_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
OUT = os.path.join(ROOT, "ami", "manual")
RAW = os.path.join(ROOT, "raw", "ami")
MEETINGS = ["ES2002a", "ES2004a", "IS1000a", "TS3003a"]
SPLITS = ["train", "validation", "test"]
BASE = "https://datasets-server.huggingface.co/filter"
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")


def fetch_meeting(meeting: str) -> tuple[list, str]:
    for split in SPLITS:  # the corpus split of a meeting is not known beforehand
        rows = fetch_split(meeting, split)
        if rows:
            return rows, split
    raise RuntimeError(f"no manual segments for {meeting} in {SPLITS}")


def fetch_split(meeting: str, split: str) -> list:
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {
                "dataset": "edinburghcstr/ami",
                "config": "ihm",
                "split": split,
                "where": f"\"meeting_id\"='{meeting}'",
                "offset": offset,
                "length": 100,
            }
        )
        url = f"{BASE}?{query}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for attempt in range(1, 5):
            try:
                with opener.open(url, timeout=90) as response:
                    data = json.load(response)
                break
            except Exception as exc:  # noqa: BLE001 - retry on transport errors
                print(
                    f"  {meeting}/{split} offset={offset} attempt {attempt}: {type(exc).__name__}: {exc}"
                )
                time.sleep(3 * attempt)
        else:
            raise RuntimeError(f"filter failed for {meeting}/{split} offset={offset}")
        if "error" in data:
            raise RuntimeError(f"{meeting}/{split}: {data['error']}")
        total = int(data.get("num_rows_total", 0))
        if not total:
            return []
        batch = [item["row"] for item in data.get("rows", [])]
        rows.extend(batch)
        print(f"  {meeting}/{split}: {len(rows)}/{total}", flush=True)
        if not batch or len(rows) >= total:
            break
        offset += len(batch)
    for row in rows:
        row.pop("audio", None)
    return rows


def load_channel(meeting: str, index: int) -> np.ndarray:
    wave, sr = sf.read(os.path.join(RAW, f"{meeting}.Headset-{index}.wav"), dtype="float32")
    assert sr == 16000, sr
    return wave


def rms_db(wave: np.ndarray, start: float, end: float) -> float:
    a, b = int(start * 16000), int(end * 16000)
    piece = wave[a:b]
    if piece.size == 0:
        return -120.0
    return float(10 * np.log10(np.mean(piece**2) + 1e-12))


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    old = {}
    with open(os.path.join(ROOT, "ami", "manifest.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                old[os.path.basename(row["path"]).split(".")[0]] = row
    manifest, check = [], {}
    for meeting in MEETINGS:
        print(meeting, flush=True)
        rows, split = fetch_meeting(meeting)
        rows.sort(key=lambda r: (float(r["begin_time"]), r["speaker_id"]))
        with open(os.path.join(OUT, f"{meeting}.segments.json"), "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=0)
        channels = {k: load_channel(meeting, k) for k in range(4)}
        loudest, margin = 0, []
        with open(os.path.join(OUT, f"{meeting}.rttm"), "w", encoding="utf-8") as handle:
            for row in rows:
                start, end = float(row["begin_time"]), float(row["end_time"])
                if end <= start:
                    continue
                handle.write(
                    f"SPEAKER {meeting} 1 {start:.3f} {end - start:.3f} "
                    f"<NA> <NA> {row['speaker_id']} <NA> <NA>\n"
                )
                if end - start < 0.3:
                    continue
                own = int(row["microphone_id"][1:])
                levels = [rms_db(channels[k], start, end) for k in range(4)]
                others = max(level for k, level in enumerate(levels) if k != own)
                loudest += levels[own] >= others
                margin.append(levels[own] - others)
        check[meeting] = {
            "corpus_split": split,
            "segments": len(rows),
            "speakers": sorted({r["speaker_id"] for r in rows}),
            "mic_to_speaker": sorted({(r["microphone_id"], r["speaker_id"]) for r in rows}),
            "own_channel_loudest_share": round(loudest / max(1, len(margin)), 3),
            "own_minus_others_db_median": round(float(np.median(margin)), 1) if margin else None,
        }
        print(f"  channel check: {check[meeting]}", flush=True)
        base = old[meeting]
        manifest.append(
            {
                **base,
                "split": "ami_manual",
                "rttm": f"ami/manual/{meeting}.rttm",
                "n_speakers": len(check[meeting]["speakers"]),
                "speakers": check[meeting]["speakers"],
                "reference": "edinburghcstr/ami ihm manual segments (speaker_id, begin_time, end_time)",
            }
        )
    with open(os.path.join(OUT, "manifest.jsonl"), "w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row) + "\n")
    with open(os.path.join(OUT, "channel_check.json"), "w", encoding="utf-8") as handle:
        json.dump(check, handle, indent=1)
    print("done ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
