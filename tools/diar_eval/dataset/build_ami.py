# ruff: noqa: N806  -- matrix variables keep mathematical notation
#!/usr/bin/env python
"""build_ami.py -- AMI meeting reference for diarization from the individual headset channels.

For each meeting: raw/ami/<M>.Headset-{0..3}.wav (individual close-talk channels, time-aligned with the mix)
and raw/ami/<M>.Mix-Headset.wav.  Reference turns per channel from an energy VAD:
  * 20 ms frames (non-overlapping), frame level = 10*log10(mean frame power)
  * channel active speech level = ITU-T P.56 (iterative) active speech level of the frame powers
  * speech frame = level > (active speech level - 18 dB)
  * post-processing: drop speech runs < 300 ms, close gaps < 300 ms, drop speech runs < 300 ms again, no padding
  * channel i -> speaker label spk_i (channel index).  Names are NOT assumed: if words/<M>.words.xml can be
    fetched, per-speaker word spans are used as *evidence* (which channel is loudest during a named speaker's
    words) and the inferred channel->name mapping + margins are reported in ami/channel_map_evidence.json.
Outputs: ami/<M>.Mix-Headset.wav (copy), ami/<M>.rttm, ami/manifest.jsonl, ami/vad_details.json
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
import json
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

ROOT = os.environ.get("DIAR_EVAL_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
RAW = os.path.join(ROOT, "raw", "ami")
OUT = os.path.join(ROOT, "ami")
SR = 16000
FRAME_S = 0.02
REL_DB = 18.0
FLOOR_MARGIN_DB = 10.0
MIN_SPEECH_S = 0.30
MIN_GAP_S = 0.30
MEETINGS = ["ES2002a", "ES2004a", "IS1000a", "TS3003a"]
MIRROR = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"


def fetch(url, timeout=60):
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # no proxy
    with op.open(url, timeout=timeout) as r:
        return r.read()


def frame_db(x):
    fl = int(FRAME_S * SR)
    n = len(x) // fl
    fr = x[: n * fl].astype(np.float64).reshape(n, fl)
    return 10.0 * np.log10(np.mean(fr**2, axis=1) + 1e-12)


def active_speech_level(fdb, rel_db=REL_DB, floor_margin_db=FLOOR_MARGIN_DB, use_floor=True):
    """ITU-T P.56 active speech level: A <- power-mean of frames >= A - rel_db, iterated from the top.
    Background floor: the threshold never falls below B + floor_margin_db, where B is the power-mean of the
    quiet half of the frames.  Without the floor the iteration 'crawls' into the crosstalk on channels whose
    own speech is < ~20 dB above the (broad) crosstalk distribution.  Returns (A_db, B_db, threshold_db, floor_active)."""
    p = 10.0 ** (fdb / 10.0)
    b_db = 10.0 * np.log10(p[fdb <= np.median(fdb)].mean())
    floor_db = b_db + floor_margin_db
    a = float(fdb.max())
    thr = a - rel_db
    for _ in range(500):
        thr = max(a - rel_db, floor_db) if use_floor else (a - rel_db)
        new = 10.0 * np.log10(p[fdb >= thr].mean())
        if abs(new - a) < 0.01:
            break
        a = new
    thr = max(a - rel_db, floor_db) if use_floor else (a - rel_db)
    return a, b_db, thr, bool(use_floor and thr == floor_db)


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


def vad(fdb):
    asl, b_db, thr, floor_active = active_speech_level(fdb, use_floor=True)
    _, _, thr_p56, _ = active_speech_level(fdb, use_floor=False)
    sp = fdb > thr
    raw_frac_p56 = float(np.mean(fdb > thr_p56))
    mf = int(round(MIN_SPEECH_S / FRAME_S))
    mg = int(round(MIN_GAP_S / FRAME_S))
    for _ in range(2):  # pass 1: drop short speech; pass 2: (after gap closing) drop again
        s, e = runs(sp)
        sp[:] = False
        for a, b in zip(s, e, strict=False):
            if b - a >= mf:
                sp[a:b] = True
        if _ == 0:  # close short interior gaps once
            s, e = runs(~sp)
            for a, b in zip(s, e, strict=False):
                if a > 0 and b < len(sp) and (b - a) < mg:
                    sp[a:b] = True
    s, e = runs(sp)
    segs = [(a * FRAME_S, b * FRAME_S) for a, b in zip(s, e, strict=False)]
    info = {
        "active_speech_level_db": round(asl, 2),
        "background_level_db": round(b_db, 2),
        "threshold_db": round(thr, 2),
        "floor_active": floor_active,
        "p56_unguarded_threshold_db": round(thr_p56, 2),
        "p56_unguarded_raw_fraction": round(raw_frac_p56, 4),
        "raw_fraction_before_smoothing": round(float(np.mean(fdb > thr)), 4),
    }
    return segs, info, float(sp.mean())


def parse_words(xml_bytes):
    """Return list of (start, end, speaker) for <w ...> elements in AMI words.xml."""
    root = ET.fromstring(xml_bytes)
    out = []
    for w in root.iter("w"):
        st, en, spk = w.get("starttime"), w.get("endtime"), w.get("spk")
        if st is not None and en is not None and spk:
            out.append((float(st), float(en), spk))
    return out


def parse_info_persons(path):
    root = ET.parse(path).getroot()
    return [(p.get("id"), p.get("name"), p.get("role")) for p in root.iter("person")]


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    manifest, details, evidence = [], {}, {}
    for M in MEETINGS:
        tM = time.time()
        mix_path = os.path.join(RAW, f"{M}.Mix-Headset.wav")
        ch_paths = [os.path.join(RAW, f"{M}.Headset-{i}.wav") for i in range(4)]
        for p in [mix_path] + ch_paths:
            info = sf.info(p)
            assert info.samplerate == SR and info.channels == 1, (p, info.samplerate, info.channels)
            assert os.path.getsize(p) > 1_000_000, ("truncated download", p)
        mix, sr = sf.read(mix_path, dtype="float32")
        assert sr == SR
        dur_mix = len(mix) / SR
        nfr = len(mix) // int(FRAME_S * SR)

        # consistency check: the mix should be ~ the sum of the headset channels (AMI docs)
        ch = [sf.read(p, dtype="float32")[0] for p in ch_paths]
        n = min(len(mix), *(len(c) for c in ch))
        corr = float(np.corrcoef(mix[:n], sum(c[:n] for c in ch))[0, 1])

        fdb = [frame_db(c) for c in ch]
        segs_all, spk_frac, vad_info, rows = {}, {}, {}, []
        active = np.zeros((4, nfr), bool)
        for i in range(4):
            segs, info, frac = vad(fdb[i])
            segs = [
                (max(0.0, a), min(dur_mix, b)) for a, b in segs if a < dur_mix
            ]  # clamp to mix duration
            segs = [(a, b) for a, b in segs if b - a > 0]
            segs_all[i], vad_info[f"spk_{i}"], spk_frac[f"spk_{i}"] = segs, info, round(frac, 4)
            for a, b in segs:
                a_ms, b_ms = int(round(a * 1000)), int(round(b * 1000))
                rows.append(
                    (
                        a,
                        i,
                        f"SPEAKER {M} 1 {a_ms / 1000:.3f} {(b_ms - a_ms) / 1000:.3f} <NA> <NA> spk_{i} <NA> <NA>",
                    )
                )
                active[i, int(a / FRAME_S) : int(b / FRAME_S)] = True
        rows.sort(key=lambda r: (r[0], r[1]))
        with open(os.path.join(OUT, f"{M}.rttm"), "w") as f:
            f.write("\n".join(r[2] for r in rows) + "\n")

        cnt = active.sum(axis=0)
        overlap_frac = float(np.mean(cnt >= 2))
        any_frac = float(np.mean(cnt >= 1))
        shutil.copyfile(mix_path, os.path.join(OUT, f"{M}.Mix-Headset.wav"))

        # ---- evidence for channel -> name mapping from the manual word annotations (if retrievable)
        ev = {
            "status": "words.xml not available; mapping to names unknown -> spk_i = channel index"
        }
        try:
            wx = fetch(f"{MIRROR}/{M}/words/{M}.words.xml")
            words = parse_words(wx)
            int(FRAME_S * SR)
            pw = [10.0 ** (f / 10.0) for f in fdb]
            names = sorted({w[2] for w in words})
            mat = np.zeros((len(names), 4))
            cntw = np.zeros(len(names))
            for st, en, spk in words:
                a, b = int(st / FRAME_S), int(en / FRAME_S)
                if b <= a or b > nfr:
                    continue
                k = names.index(spk)
                mat[k] += np.array([pw[i][a:b].mean() for i in range(4)])
                cntw[k] += 1
            mat = 10.0 * np.log10(mat / np.maximum(cntw, 1)[:, None])
            best = mat.argmax(axis=1)
            srt = np.sort(mat, axis=1)
            margin = srt[:, -1] - srt[:, -2]
            persons = parse_info_persons(os.path.join(ROOT, "raw", f"ami_{M}.info.xml"))
            info_order = [p[1] for p in persons]
            ch2name = {f"spk_{int(b)}": nm for nm, b in zip(names, best, strict=False)}
            bij = len(set(best.tolist())) == 4
            order_matches_info = [
                ch2name[f"spk_{i}"] for i in range(4) if f"spk_{i}" in ch2name
            ] == info_order
            ev = {
                "status": "evidence from words.xml: mean channel energy (dB) during each named speaker's words",
                "source": f"{MIRROR}/{M}/words/{M}.words.xml",
                "n_words": len(words),
                "energy_db_speaker_x_channel": {
                    nm: {f"spk_{i}": round(float(mat[k, i]), 1) for i in range(4)}
                    for k, nm in enumerate(names)
                },
                "inferred_channel_to_name": ch2name,
                "margin_db_best_minus_second": {
                    nm: round(float(margin[k]), 1) for k, nm in enumerate(names)
                },
                "bijective": bool(bij),
                "min_margin_db": round(float(margin.min()), 1),
                "info_xml_person_order": info_order,
                "channel_order_equals_info_xml_order": bool(order_matches_info),
                "labels_used_in_rttm": "spk_i = Headset-i (channel index); names are only reported here",
            }
        except Exception as e:  # noqa
            ev = {
                "status": f"words.xml evidence unavailable ({type(e).__name__}: {str(e)[:80]}) -> spk_i = channel index"
            }
        evidence[M] = ev

        manifest.append(
            {
                "id": M,
                "split": "ami",
                "path": f"ami/{M}.Mix-Headset.wav",
                "rttm": f"ami/{M}.rttm",
                "duration_s": round(dur_mix, 3),
                "n_speakers": 4,
                "condition": "real_meeting",
                "snr_db": None,
                "reverb": False,
                "speakers": [f"spk_{i}" for i in range(4)],
                "seed": None,
            }
        )
        details[M] = {
            "duration_s": round(dur_mix, 3),
            "channel_frames": [len(c) for c in ch],
            "mix_frames": len(mix),
            "corr_mix_vs_sum_of_channels": round(corr, 4),
            "active_speech_level_db": {k: v["active_speech_level_db"] for k, v in vad_info.items()},
            "vad_thresholds": vad_info,
            "speech_fraction_per_channel": spk_frac,
            "n_segments_per_channel": {f"spk_{i}": len(segs_all[i]) for i in range(4)},
            "overlap_fraction_ge2": round(overlap_frac, 4),
            "any_speech_fraction": round(any_frac, 4),
            "vad_params": {
                "frame_s": FRAME_S,
                "threshold": "max(active_level - 18 dB, background_level + 10 dB)",
                "min_speech_s": MIN_SPEECH_S,
                "min_gap_s": MIN_GAP_S,
                "pad_s": 0,
            },
            "wall_s": round(time.time() - tM, 1),
        }
        print(
            f"{M}: {dur_mix:.1f}s, speech/ch={spk_frac}, overlap={overlap_frac:.3f}, corr(mix,sum)={corr:.3f}, "
            f"evidence={evidence[M]['status'][:60]}",
            flush=True,
        )

    with open(os.path.join(OUT, "manifest.jsonl"), "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    with open(os.path.join(OUT, "vad_details.json"), "w") as f:
        json.dump({"meetings": details, "wall_s": round(time.time() - t0, 1)}, f, indent=1)
    with open(os.path.join(OUT, "channel_map_evidence.json"), "w") as f:
        json.dump(evidence, f, indent=1)
    print(f"DONE AMI in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
