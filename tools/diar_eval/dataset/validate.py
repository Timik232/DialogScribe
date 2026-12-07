#!/usr/bin/env python
"""validate.py -- validation of the diarization evaluation set (sim + AMI).

Checks (all results -> validation.json):
  * every wav: 16 kHz, mono, PCM16; duration matches manifest duration_s
  * RTTM: standard line format; rows inside [0, duration]; no overlaps between rows of the same speaker
  * per split: files, total minutes, speech fraction (union of rows / duration) min..max
  * sim: speaker counts per split match the brief; dev/test speakers disjoint; babble speakers only test-other;
         every speaker count appears in >1 condition; 1-speaker files have >=2 long gaps (>=1.5 s)
  * 3 simulated files with configured SNR (one babble, one noise, one reverb+babble): re-read the wav and
    compare RMS inside reference speech with the noise floor in gaps (for reverb also excluding the first
    250 ms of each gap, where the reverb tail dominates).
"""

import json
import os
import re

import numpy as np
import soundfile as sf

ROOT = os.environ.get("DIAR_EVAL_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
SR = 16000
RTTM_RE = re.compile(r"^SPEAKER (\S+) 1 (\d+\.\d{3}) (\d+\.\d{3}) <NA> <NA> (\S+) <NA> <NA>$")
DEV_COUNTS = sorted([1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6])
TEST_COUNTS = sorted([1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 6, 6])


def load_manifest(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_rttm(path, file_id, dur):
    rows, errors = [], []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")
            m = RTTM_RE.match(line)
            if not m:
                errors.append(f"bad format line {ln}: {line}")
                continue
            fid, s, d, spk = m.group(1), float(m.group(2)), float(m.group(3)), m.group(4)
            if fid != file_id:
                errors.append(f"line {ln}: file id {fid} != {file_id}")
            if s < 0 or s + d > dur + 1e-6:
                errors.append(f"line {ln}: [{s},{s + d}] outside [0,{dur}]")
            if d <= 0:
                errors.append(f"line {ln}: non-positive duration")
            rows.append((s, s + d, spk))
    by = {}
    for s, e, spk in rows:
        by.setdefault(spk, []).append((s, e))
    for spk, segs in by.items():
        segs.sort()
        for (s1, e1), (s2, e2) in zip(segs, segs[1:], strict=False):
            if s2 < e1 - 1e-6:
                errors.append(f"overlap within speaker {spk}: [{s1},{e1}] vs [{s2},{e2}]")
    return rows, errors


def union_seconds(rows, dur):
    if not rows:
        return 0.0
    segs = sorted((s, e) for s, e, _ in rows)
    tot, cs, ce = 0.0, segs[0][0], segs[0][1]
    for s, e in segs[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    tot += ce - cs
    return tot


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)


def snr_check(row, details_map):
    path = os.path.join(ROOT, row["path"])
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR
    rows, _ = read_rttm(os.path.join(ROOT, row["rttm"]), row["id"], len(x) / SR)
    mask = np.zeros(len(x), bool)
    for s, e, _ in rows:
        mask[int(round(s * SR)) : int(round(e * SR))] = True
    speech_db = rms_db(x[mask])
    gap_mask = ~mask
    res = {
        "id": row["id"],
        "condition": row["condition"],
        "reverb": row["reverb"],
        "snr_configured_db": row["snr_db"],
        "rms_speech_dbfs": round(float(speech_db), 2),
    }
    if row["reverb"]:
        # exclude the first 250 ms of every gap (reverb tail, T60 0.4 s) and the final tail of the file
        g = gap_mask.copy()
        idx = np.where(g)[0]
        if len(idx):
            breaks = np.where(np.diff(idx) > 1)[0]
            starts = np.concatenate([[idx[0]], idx[breaks + 1]])
            for st in starts:
                g[st : st + int(0.25 * SR)] = False
        nf_all = rms_db(x[gap_mask])
        nf_tailfree = rms_db(x[g]) if g.any() else float("nan")
        res.update(
            {
                "noise_floor_gaps_dbfs_all": round(float(nf_all), 2),
                "noise_floor_gaps_dbfs_excl_first_250ms": round(float(nf_tailfree), 2),
                "snr_measured_db_all_gaps": round(float(speech_db - nf_all), 2),
                "snr_measured_db_excl_tail": round(float(speech_db - nf_tailfree), 2),
                "criterion": "snr_measured_db_excl_tail >= snr_configured_db",
                "pass": bool((speech_db - nf_tailfree) >= row["snr_db"]),
            }
        )
    else:
        nf = rms_db(x[gap_mask])
        res.update(
            {
                "noise_floor_gaps_dbfs_all": round(float(nf), 2),
                "snr_measured_db_all_gaps": round(float(speech_db - nf), 2),
                "criterion": "snr_measured_db_all_gaps >= snr_configured_db",
                "pass": bool((speech_db - nf) >= row["snr_db"]),
            }
        )
    return res


def validate_split(rows, label, out):
    files, total_s, sf_min, sf_max, problems, n_turns = 0, 0.0, 1.0, 0.0, [], 0
    per_file = []
    for r in rows:
        path = os.path.join(ROOT, r["path"])
        info = sf.info(path)
        dur = info.frames / info.samplerate
        if info.samplerate != SR:
            problems.append(f"{r['id']}: samplerate {info.samplerate}")
        if info.channels != 1:
            problems.append(f"{r['id']}: {info.channels} channels")
        if info.subtype != "PCM_16":
            problems.append(f"{r['id']}: subtype {info.subtype}")
        if abs(dur - r["duration_s"]) > 0.002:
            problems.append(f"{r['id']}: duration {dur:.4f} != manifest {r['duration_s']}")
        rttm_rows, errs = read_rttm(os.path.join(ROOT, r["rttm"]), r["id"], dur)
        problems += [f"{r['id']}: {e}" for e in errs]
        spk_in_rttm = sorted({s for _, _, s in rttm_rows})
        if spk_in_rttm != sorted(r["speakers"]):
            problems.append(f"{r['id']}: rttm speakers {spk_in_rttm} != manifest {r['speakers']}")
        if len(spk_in_rttm) != r["n_speakers"]:
            problems.append(f"{r['id']}: n_speakers mismatch")
        frac = union_seconds(rttm_rows, dur) / dur
        sf_min, sf_max = min(sf_min, frac), max(sf_max, frac)
        files += 1
        total_s += dur
        n_turns += len(rttm_rows)
        per_file.append(
            {
                "id": r["id"],
                "duration_s": round(dur, 3),
                "n_speakers": r["n_speakers"],
                "condition": r["condition"],
                "snr_db": r["snr_db"],
                "reverb": r["reverb"],
                "n_turns": len(rttm_rows),
                "speech_fraction": round(frac, 4),
            }
        )
    out[label] = {
        "files": files,
        "total_minutes": round(total_s / 60, 2),
        "speech_fraction_min": round(sf_min, 4),
        "speech_fraction_max": round(sf_max, 4),
        "total_turns": n_turns,
        "problems": problems,
        "per_file": per_file,
    }
    return rows


def main():
    res = {}
    sim = load_manifest(os.path.join(ROOT, "sim", "manifest.jsonl"))
    details = json.load(open(os.path.join(ROOT, "sim", "build_details.json")))
    validate_split([r for r in sim if r["split"] == "dev"], "dev", res)
    validate_split([r for r in sim if r["split"] == "test"], "test", res)
    ami_path = os.path.join(ROOT, "ami", "manifest.jsonl")
    if os.path.exists(ami_path):
        validate_split(load_manifest(ami_path), "ami", res)
    else:
        res["ami"] = {"files": 0, "problems": ["ami/manifest.jsonl missing"]}

    # --- sim-specific structural checks
    sim_checks = {}
    dev_counts = sorted(r["n_speakers"] for r in sim if r["split"] == "dev")
    test_counts = sorted(r["n_speakers"] for r in sim if r["split"] == "test")
    sim_checks["dev_counts_match_brief"] = dev_counts == DEV_COUNTS
    sim_checks["test_counts_match_brief"] = test_counts == TEST_COUNTS
    dev_spk = {s for r in sim if r["split"] == "dev" for s in r["speakers"]}
    test_spk = {s for r in sim if r["split"] == "test" for s in r["speakers"]}
    sim_checks["dev_test_speakers_disjoint"] = not (dev_spk & test_spk)
    sim_checks["n_dev_speakers"] = len(dev_spk)
    sim_checks["n_test_speakers"] = len(test_spk)
    sim_checks["all_dev_pool_speakers_used"] = dev_spk == set(details["dev_speakers"])
    sim_checks["all_test_pool_speakers_used"] = test_spk == set(details["test_speakers"])
    sim_checks["dev_pool_size"] = len(details["dev_speakers"])
    sim_checks["test_pool_size"] = len(details["test_speakers"])
    babble_spk = {b for f in details["files"] for b in f["babble_speakers"]}
    other_spk = set(details["babble_speakers_pool"])
    clean_spk = set(details["dev_speakers"]) | set(details["test_speakers"])
    sim_checks["babble_speakers_subset_of_test_other"] = babble_spk <= other_spk
    sim_checks["babble_speakers_disjoint_from_clean_speakers"] = not (babble_spk & clean_spk)
    sim_checks["n_babble_speakers_used"] = len(babble_spk)
    sim_checks["min_babble_speakers_per_file"] = min(
        len(f["babble_speakers"]) for f in details["files"] if f["babble_speakers"]
    )
    cond_by_count = {}
    fine_by_count = {}
    for r, _f in zip(sim, details["files"], strict=False):
        cond_by_count.setdefault(r["n_speakers"], set()).add(r["condition"])
        fine_by_count.setdefault(r["n_speakers"], set()).add(
            r["condition"]
            + ("+babble" if (r["condition"] == "reverb" and r["snr_db"] is not None) else "")
        )
    sim_checks["every_count_in_multiple_conditions"] = all(
        len(v) >= 2 for v in cond_by_count.values()
    )
    sim_checks["every_count_in_multiple_fine_conditions"] = all(
        len(v) >= 2 for v in fine_by_count.values()
    )
    sim_checks["conditions_by_count"] = {
        str(k): sorted(v) for k, v in sorted(cond_by_count.items())
    }
    sim_checks["single_speaker_files_min_long_gaps"] = min(
        f["long_gaps"] for f in details["files"] if f["id"].split("_")[2].startswith("1spk")
    )
    cond_dist = {}
    for r in sim:
        key = r["condition"] + (
            "+babble" if (r["condition"] == "reverb" and r["snr_db"] is not None) else ""
        )
        cond_dist.setdefault(r["split"], {}).setdefault(key, 0)
        cond_dist[r["split"]][key] += 1
        cond_dist.setdefault("all", {}).setdefault(key, 0)
        cond_dist["all"][key] += 1
    sim_checks["condition_distribution"] = cond_dist
    sim_checks["duration_min_s"] = min(r["duration_s"] for r in sim)
    sim_checks["duration_max_s"] = max(r["duration_s"] for r in sim)
    sim_checks["all_pass"] = all(v for k, v in sim_checks.items() if isinstance(v, bool))
    res["sim_checks"] = sim_checks

    # --- 3-file SNR verification (one babble, one noise, one reverb+babble)
    picks = []
    for key in ("babble", "noise", "reverb+babble"):
        for r in sim:
            k = r["condition"] + (
                "+babble" if (r["condition"] == "reverb" and r["snr_db"] is not None) else ""
            )
            if k == key and r not in picks:
                picks.append(r)
                break
    res["snr_checks"] = [snr_check(r, details) for r in picks]
    res["snr_checks_all_pass"] = all(c["pass"] for c in res["snr_checks"])

    all_problems = []
    for k in ("dev", "test", "ami"):
        all_problems += res[k]["problems"]
    res["all_pass"] = (not all_problems) and sim_checks["all_pass"] and res["snr_checks_all_pass"]
    with open(os.path.join(ROOT, "validation.json"), "w") as f:
        json.dump(res, f, indent=1)
    # console summary
    for k in ("dev", "test", "ami"):
        v = res[k]
        if v["files"] == 0:
            print(f"{k}: no files; problems={v['problems']}")
            continue
        print(
            f"{k}: files={v['files']} minutes={v['total_minutes']} speech_fraction={v['speech_fraction_min']}..{v['speech_fraction_max']} turns={v['total_turns']} problems={len(v['problems'])}"
        )
        for p in v["problems"][:20]:
            print("   PROBLEM:", p)
    print("sim_checks:", {k: v for k, v in sim_checks.items() if isinstance(v, (bool, int))})
    print("condition_distribution:", json.dumps(cond_dist))
    for c in res["snr_checks"]:
        print("snr:", {k: v for k, v in c.items() if k != "id"}, c["id"])
    print("ALL_PASS =", res["all_pass"])
    if all_problems:
        print("PROBLEMS:", all_problems[:20])


if __name__ == "__main__":
    main()
