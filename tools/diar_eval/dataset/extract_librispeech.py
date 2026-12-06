#!/usr/bin/env python
"""Extract LibriSpeech test-clean / test-other from the Hugging Face parquet mirrors
(openslr/librispeech_asr, all/test.clean + all/test.other) into the standard
LibriSpeech directory layout:  raw/LibriSpeech/<subset>/<spk>/<chapter>/<spk>-<chap>-<utt>.flac (+ trans.txt).

The FLAC bytes in the parquet are the original OpenSLR files (HF stores them verbatim), so the result is
byte-identical in content to extracting the official tarballs. Used because direct downloads from
www.openslr.org and its mirrors stalled (one TCP window, then 0 B/s) from this host.

Usage: python scripts/extract_librispeech.py
"""

import hashlib
import io
import json
import os
import sys
import time

ROOT = os.environ.get("DIAR_EVAL_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, os.path.join(ROOT, "pylibs"))
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402

SR = 16000
SOURCES = [
    ("test-clean", "hf_test.clean.parquet", 40, 2620),
    ("test-other", "hf_test.other.parquet", 33, 2939),  # official: 33 speakers, 2939 utts
]


def main():
    t0 = time.time()
    summary = {}
    for subset, fname, exp_spk, exp_utt in SOURCES:
        src = os.path.join(ROOT, "raw", fname)
        outdir = os.path.join(ROOT, "raw", "LibriSpeech", subset)
        os.makedirs(outdir, exist_ok=True)
        pf = pq.ParquetFile(src)
        n_utt, spks, total_sec, md5s = 0, set(), 0.0, {}
        trans = {}
        cols = [
            c
            for c in ["id", "speaker_id", "chapter_id", "text", "audio"]
            if c in pf.schema_arrow.names
        ]
        for batch in pf.iter_batches(batch_size=32, columns=cols):
            for row in batch.to_pylist():
                uid = row["id"]
                spk, chap, _utt = uid.split("-")
                assert str(row["speaker_id"]) == spk, (row["speaker_id"], spk)
                audio = row["audio"]
                b = audio["bytes"] if isinstance(audio, dict) else audio
                data, sr = sf.read(io.BytesIO(b), dtype="float32")
                assert sr == SR and data.ndim == 1, (sr, data.shape)
                d = os.path.join(outdir, spk, chap)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, uid + ".flac"), "wb") as f:
                    f.write(b)
                trans.setdefault(d, []).append((uid, row["text"]))
                n_utt += 1
                spks.add(spk)
                total_sec += len(data) / SR
                if n_utt % 500 == 0:
                    md5s[uid] = hashlib.md5(b).hexdigest()
        for d, items in trans.items():
            with open(os.path.join(d, "trans.txt"), "w") as f:
                for uid, text in items:
                    f.write(f"{uid} {text}\n")
        summary[subset] = {
            "utterances": n_utt,
            "speakers": len(spks),
            "hours": round(total_sec / 3600, 3),
            "expected_utterances": exp_utt,
            "expected_speakers": exp_spk,
            "ok": (n_utt == exp_utt and len(spks) == exp_spk),
            "sample_flac_md5": md5s,
            "hf_file": fname,
        }
        print(
            f"{subset}: {n_utt} utts (expected {exp_utt}), {len(spks)} speakers (expected {exp_spk}), "
            f"{total_sec / 3600:.2f} h, ok={summary[subset]['ok']}",
            flush=True,
        )
    summary["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(ROOT, "raw", "librispeech_extract_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    bad = [s for s in summary if isinstance(summary[s], dict) and not summary[s]["ok"]]
    if bad:
        print("MISMATCH:", bad)
        sys.exit(1)


if __name__ == "__main__":
    main()
