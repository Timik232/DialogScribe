# ruff: noqa: N806  -- matrix variables keep mathematical notation
#!/usr/bin/env python
"""build_sim.py -- simulated multi-speaker conversations for speaker-diarization evaluation.

Source speech : LibriSpeech test-clean (40 speakers)            -> raw/LibriSpeech/test-clean
Babble noise  : LibriSpeech test-other (33 speakers, >=8 used) -> raw/LibriSpeech/test-other
Output        : sim/dev/*.wav+*.rttm, sim/test/*.wav+*.rttm, sim/manifest.jsonl, sim/build_details.json

Rules implemented (from the build brief):
  * 40 test-clean speakers split disjointly: 14 dev / 26 test.  Babble uses ONLY test-other speakers.
  * dev: 12 files, speaker counts [1,1,2,2,2,3,3,3,4,4,5,6]; test: 24 files, counts
    [1,1,1,2,2,2,2,2,2,3,3,3,3,3,3,4,4,4,4,4,5,5,6,6].  File length 240-420 s.
  * next speaker != previous speaker (for n>=2); a turn = consecutive utterances of one speaker until the
    turn length >= U(3,25) s (an utterance is never split).  Gap between turns U(0.2,1.2) s; with p=0.1 the
    gap is U(1.5,5) s.  Per-speaker gain U(-3,+3) dB.
  * conditions: ~1/3 clean, ~1/3 babble/noise, ~1/3 reverb(+babble); every speaker count appears in >1 condition.
      babble : >=8 test-other speakers mixed at speech-weighted SNR 10/15/20 dB
      noise  : synthetic pink-ish stationary noise at SNR U(10,20) dB
      reverb : (clean | speech+babble) convolved with a synthetic RIR (direct path first, exponentially
               decaying noise tail, T60 ~0.4 s)
  * reference RTTM = exact turn placement; one row per turn.
Reproducibility: global SEED; per-file rng = default_rng(SEED + split_offset + idx).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
import json
import math
import time

import numpy as np
import soundfile as sf

ROOT = os.environ.get("DIAR_EVAL_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
SR = 16000
SEED = 20261206
MIN_LEN_S, MAX_LEN_S = 240.0, 420.0
DEV_COUNTS = [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6]
TEST_COUNTS = [1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 6, 6]
N_DEV_SPK = 14
SPLIT_OFFSET = {"dev": 0, "test": 1000}
CLEAN_DIR = os.path.join(ROOT, "raw", "LibriSpeech", "test-clean")
OTHER_DIR = os.path.join(ROOT, "raw", "LibriSpeech", "test-other")
OUT_DIR = os.path.join(ROOT, "sim")


# ----------------------------------------------------------------------------- source scanning
def scan(root):
    """spk -> [(flac_path, n_frames), ...] sorted by chapter/utterance."""
    spks = {}
    for spk in sorted(os.listdir(root)):
        d = os.path.join(root, spk)
        if not os.path.isdir(d):
            continue
        utts = []
        for chap in sorted(os.listdir(d)):
            cd = os.path.join(d, chap)
            if not os.path.isdir(cd):
                continue
            for f in sorted(os.listdir(cd)):
                if f.endswith(".flac"):
                    p = os.path.join(cd, f)
                    info = sf.info(p)
                    assert info.samplerate == SR and info.channels == 1, p
                    utts.append((p, info.frames))
        spks[spk] = utts
    return spks


def read(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR
    return x


class SpeakerStream:
    """Shuffled utterance stream of one speaker (wraps around when exhausted). Decoded on demand."""

    def __init__(self, rng, utts):
        self.utts = utts
        self.order = rng.permutation(len(utts))
        self.k = 0
        self.cache = {}
        self.used = []

    def next(self):
        p, n = self.utts[int(self.order[self.k % len(self.utts)])]
        self.k += 1
        if p not in self.cache:
            self.cache[p] = read(p)
        self.used.append(os.path.basename(p)[:-5])
        return self.cache[p], n


# ----------------------------------------------------------------------------- generators
def pink_noise(rng, n):
    """Pink-ish (1/f power ~ 1/f, i.e. -3 dB/oct above 50 Hz) stationary noise, unit RMS."""
    w = rng.standard_normal(n)
    X = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    shape = 1.0 / np.sqrt(np.maximum(f, 50.0))
    y = np.fft.irfft(X * shape, n=n)
    y = y - y.mean()
    return (y / np.sqrt(np.mean(y**2))).astype(np.float32)


def make_rir(rng, t60=0.4, length_s=0.6, reflection_gain=0.35, direct_delay_ms=1.0):
    """Synthetic room impulse: unit direct path at t=0, then exponentially decaying Gaussian noise
    (T60 ~0.4 s) starting direct_delay_ms later. Normalised to unit energy."""
    n = int(length_s * SR)
    t = np.arange(n) / SR
    env = np.exp(-6.9 * t / t60)
    tail = rng.standard_normal(n) * env * reflection_gain
    tail[: int(direct_delay_ms * SR / 1000)] = 0.0
    h = tail
    h[0] = 1.0
    h /= np.sqrt(np.sum(h**2))
    return h.astype(np.float32)


def fft_convolve_same(x, h):
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)
    return y[: len(x)].astype(np.float32)


def scale_noise(speech, noise, mask, snr_db):
    """Speech-weighted SNR: speech power / noise power measured over the speech-active samples (mask)."""
    ps = float(np.mean(speech[mask] ** 2))
    pn = float(np.mean(noise[mask] ** 2))
    g = math.sqrt(ps / pn / (10.0 ** (snr_db / 10.0)))
    return noise * g


def make_babble(rng, other_spks, n_samples, cache):
    """Babble = sum of k ~ U{8..12} test-other speaker streams (shuffled utterances with pauses),
    each cut at a random offset.  Unit RMS.  Returns (babble, speaker_ids)."""
    k = int(rng.integers(8, 13))
    picks = [str(s) for s in rng.choice(sorted(other_spks), size=k, replace=False)]
    bab = np.zeros(n_samples, np.float32)
    for s in picks:
        utts = other_spks[s]
        order = rng.permutation(len(utts))
        parts, total, j = [], 0, 0
        while total < n_samples + 2 * SR:
            p, nfr = utts[int(order[j % len(utts)])]
            j += 1
            if p not in cache:
                cache[p] = read(p)
            x = cache[p]
            pause = np.zeros(int(rng.uniform(0.1, 0.6) * SR), np.float32)
            parts.append(x)
            parts.append(pause)
            total += len(x) + len(pause)
        stream = np.concatenate(parts)
        off = int(rng.integers(0, len(stream) - n_samples + 1))
        bab += stream[off : off + n_samples]
    bab /= np.sqrt(np.mean(bab**2))
    return bab.astype(np.float32), picks


# ----------------------------------------------------------------------------- planning
class Turn:
    __slots__ = ("spk", "start", "length", "segs", "pauses", "n_utts")

    def __init__(self, spk, start, length, segs, pauses, n_utts):
        self.spk, self.start, self.length, self.segs, self.pauses, self.n_utts = (
            spk,
            start,
            length,
            segs,
            pauses,
            n_utts,
        )

    def audio(self):
        if not self.pauses:
            return self.segs[0]
        out = [self.segs[0]]
        for pz, sg in zip(self.pauses, self.segs[1:], strict=False):
            out.append(np.zeros(pz, np.float32))
            out.append(sg)
        return np.concatenate(out)


def plan_file(rng, speakers, streams, n_spk, target_len_s):
    """Sequential turns with gaps. Returns (turns, file_len_samples, long_gaps)."""
    turns, pos, prev = [], 0, None
    long_gaps, total_gap = 0, 0.0
    forced_long = (
        set(rng.choice(np.arange(1, 6), size=2, replace=False).tolist()) if n_spk == 1 else set()
    )
    while True:
        if n_spk == 1:
            spk = speakers[0]
        else:
            cands = [s for s in speakers if s != prev]
            spk = cands[int(rng.integers(len(cands)))]
        target = float(rng.uniform(3.0, 25.0)) * SR
        segs, pauses, total = [], [], 0
        while True:
            x, _ = streams[spk].next()
            segs.append(x)
            total += len(x)
            if total >= target:
                break
            pauses.append(int(rng.uniform(0.05, 0.25) * SR))
            total += pauses[-1]
        length = total
        if turns and pos + length > MAX_LEN_S * SR:
            break  # would exceed 420 s -> stop here
        turns.append(Turn(spk, pos, length, segs, pauses, len(segs)))
        pos += length
        if pos >= target_len_s * SR:
            break  # reached the sampled target length (>= 240 s)
        # gap after the turn
        if (len(turns) in forced_long) or (rng.random() < 0.1):
            gap = float(rng.uniform(1.5, 5.0))
            long_gaps += 1
        else:
            gap = float(rng.uniform(0.2, 1.2))
        total_gap += gap
        pos += int(gap * SR)
        prev = spk
    return turns, pos, long_gaps, total_gap


def assign_condition(idx, n_spk):
    """Deterministic condition assignment: idx%3 -> clean | babble/noise | reverb(+babble)."""
    g = idx % 3
    if g == 0:
        return "clean", False
    if g == 1:
        return ("babble" if (idx // 3) % 2 == 0 else "noise"), False
    return "reverb", ((idx // 3) % 2 == 1)


# ----------------------------------------------------------------------------- build
def build_split(split, counts, pool_spk, other_spks, clean_spk, manifest, details):
    out_dir = os.path.join(OUT_DIR, split)
    os.makedirs(out_dir, exist_ok=True)
    cache = {}
    used_spk = set()
    for idx, n_spk in enumerate(counts):
        t_file = time.time()
        seed = SEED + SPLIT_OFFSET[split] + idx
        rng = np.random.default_rng(seed)
        cond, with_babble = assign_condition(idx, n_spk)
        # coverage-first: every pool speaker appears in >=1 file of its split before repeats are allowed
        unused = [s for s in pool_spk if s not in used_spk]
        take = (
            [str(s) for s in rng.choice(unused, size=min(n_spk, len(unused)), replace=False)]
            if unused
            else []
        )
        if len(take) < n_spk:
            rest = [s for s in pool_spk if s not in take]
            take += [str(s) for s in rng.choice(rest, size=n_spk - len(take), replace=False)]
        speakers = take
        used_spk.update(speakers)
        gains = {s: float(rng.uniform(-3.0, 3.0)) for s in speakers}
        streams = {s: SpeakerStream(rng, clean_spk[s]) for s in speakers}
        target_len = float(rng.uniform(MIN_LEN_S, MAX_LEN_S))
        turns, n_samples, long_gaps, total_gap = plan_file(
            rng, speakers, streams, n_spk, target_len
        )
        dur_s = n_samples / SR
        assert MIN_LEN_S - 1e-6 <= dur_s <= MAX_LEN_S + 1e-6, dur_s
        if n_spk >= 2:
            assert all(turns[i].spk != turns[i - 1].spk for i in range(1, len(turns)))
        if n_spk == 1:
            assert long_gaps >= 2, long_gaps

        # speech mix + speech-active mask (= reference turns, incl. intra-turn pauses)
        speech = np.zeros(n_samples, np.float32)
        mask = np.zeros(n_samples, bool)
        for t in turns:
            seg = t.audio() * (10.0 ** (gains[t.spk] / 20.0))
            speech[t.start : t.start + len(seg)] += seg
            mask[t.start : t.start + len(seg)] = True

        snr, reverb, babble_spk, rir_info, norm_db = None, False, [], None, 0.0
        if cond == "babble":
            snr = float(rng.choice([10.0, 15.0, 20.0]))
            bab, babble_spk = make_babble(rng, other_spks, n_samples, cache)
            mix = speech + scale_noise(speech, bab, mask, snr)
        elif cond == "noise":
            snr = float(np.round(rng.uniform(10.0, 20.0), 1))
            mix = speech + scale_noise(speech, pink_noise(rng, n_samples), mask, snr)
        elif cond == "reverb":
            dry = speech
            if with_babble:
                snr = float(rng.choice([10.0, 15.0, 20.0]))
                bab, babble_spk = make_babble(rng, other_spks, n_samples, cache)
                dry = speech + scale_noise(speech, bab, mask, snr)
            rir = make_rir(rng)
            rir_info = {
                "t60_s": 0.4,
                "length_s": 0.6,
                "direct_first": True,
                "energy": float(np.sum(rir**2)),
            }
            mix = fft_convolve_same(dry, rir)
            reverb = True
        else:
            mix = speech
        peak = float(np.max(np.abs(mix)))
        if peak > 0.95:
            mix = mix * (0.95 / peak)
            norm_db = float(20 * math.log10(0.95 / peak))

        file_id = f"{split}_{idx:02d}_{n_spk}spk_{cond}" + (
            "_babble" if (cond == "reverb" and with_babble) else ""
        )
        wav_rel = f"sim/{split}/{file_id}.wav"
        rttm_rel = f"sim/{split}/{file_id}.rttm"
        sf.write(os.path.join(ROOT, wav_rel), mix, SR, subtype="PCM_16")

        # RTTM: one row per turn, millisecond grid, start+dur == end (rounded) <= duration
        rows = []
        for t in turns:
            s_ms = int(round(t.start * 1000 / SR))
            e_ms = int(
                (t.start + t.length) * 1000 // SR
            )  # floor: never beyond the exact end sample
            assert e_ms <= n_samples * 1000 // SR and e_ms > s_ms
            rows.append(
                f"SPEAKER {file_id} 1 {s_ms / 1000:.3f} {(e_ms - s_ms) / 1000:.3f} <NA> <NA> {t.spk} <NA> <NA>"
            )
        with open(os.path.join(ROOT, rttm_rel), "w") as f:
            f.write("\n".join(rows) + "\n")

        manifest.append(
            {
                "id": file_id,
                "split": split,
                "path": wav_rel,
                "rttm": rttm_rel,
                "duration_s": round(n_samples / SR, 3),
                "n_speakers": n_spk,
                "condition": cond,
                "snr_db": snr,
                "reverb": reverb,
                "speakers": sorted(set(speakers)),
                "seed": seed,
            }
        )
        speech_s = sum(t.length for t in turns) / SR
        details["files"].append(
            {
                "id": file_id,
                "condition": cond,
                "with_babble": with_babble,
                "snr_db": snr,
                "reverb": reverb,
                "target_len_s": round(target_len, 2),
                "duration_s": round(dur_s, 3),
                "n_turns": len(turns),
                "n_utterances": sum(t.n_utts for t in turns),
                "speech_s": round(speech_s, 2),
                "speech_fraction": round(speech_s / dur_s, 4),
                "long_gaps": long_gaps,
                "gap_s_total": round(total_gap, 2),
                "gains_db": {k: round(v, 2) for k, v in gains.items()},
                "babble_speakers": babble_spk,
                "rir": rir_info,
                "peak_before_norm": round(peak, 4),
                "norm_db": round(norm_db, 2),
                "turn_speakers": [t.spk for t in turns],
                "utterances": {s: sorted(set(streams[s].used)) for s in speakers},
            }
        )
        print(
            f"[{split}] {file_id}: {dur_s:.1f}s, {len(turns)} turns, {n_spk} spk, snr={snr}, "
            f"spk-fraction={speech_s / dur_s:.3f}, {time.time() - t_file:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    t0 = time.time()
    clean_spk = scan(CLEAN_DIR)
    other_spk = scan(OTHER_DIR)
    assert len(clean_spk) == 40, len(clean_spk)
    all_spk = sorted(clean_spk)
    perm = np.random.default_rng(SEED).permutation(len(all_spk))
    dev_pool = sorted(all_spk[i] for i in perm[:N_DEV_SPK])
    test_pool = sorted(all_spk[i] for i in perm[N_DEV_SPK:])
    assert not (set(dev_pool) & set(test_pool)) and len(test_pool) == 26

    manifest, details = (
        [],
        {
            "seed": SEED,
            "sample_rate": SR,
            "dev_speakers": dev_pool,
            "test_speakers": test_pool,
            "babble_speakers_pool": sorted(other_spk),
            "n_dev_speakers": len(dev_pool),
            "n_test_speakers": len(test_pool),
            "rules": {
                "turn_len_target_s": "U(3,25) until >= target, utterance never split; intra-turn pause U(0.05,0.25) s",
                "gap_s": "U(0.2,1.2); with p=0.1 U(1.5,5); single-speaker files: >=2 forced long gaps",
                "gain_db": "U(-3,+3) per speaker",
                "file_len_s": "target U(240,420), hard max 420",
                "babble": "8-12 test-other speakers, speech-weighted SNR in {10,15,20} dB",
                "noise": "pink-ish (1/sqrt(f) above 50 Hz), SNR U(10,20) dB",
                "reverb": "(speech | speech+babble) * RIR(direct at t=0, exp-decaying noise, T60=0.4 s)",
                "condition_assignment": "idx%3: 0=clean, 1=babble/noise alternate, 2=reverb / reverb+babble alternate",
            },
            "files": [],
        },
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    build_split("dev", DEV_COUNTS, dev_pool, other_spk, clean_spk, manifest, details)
    build_split("test", TEST_COUNTS, test_pool, other_spk, clean_spk, manifest, details)

    # cross-checks required by the brief
    by_cond = {}
    for m in manifest:
        key = m["condition"] + (
            "+babble" if (m["condition"] == "reverb" and m["snr_db"] is not None) else ""
        )
        by_cond.setdefault(m["n_speakers"], set()).add(m["condition"])
        by_cond.setdefault(("fine", m["n_speakers"]), set()).add(key)
    bad = {k: v for k, v in by_cond.items() if not isinstance(k, tuple) and len(v) < 2}
    assert not bad, f"speaker counts appearing in <2 conditions: {bad}"
    details["counts_vs_conditions"] = {str(k): sorted(v) for k, v in by_cond.items()}

    with open(os.path.join(OUT_DIR, "manifest.jsonl"), "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    details["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT_DIR, "build_details.json"), "w") as f:
        json.dump(details, f, indent=1)
    print(
        f"DONE: {len(manifest)} files in {details['wall_s']}s; dev spk={len(dev_pool)}, test spk={len(test_pool)}"
    )
    assert len({s for m in manifest if m["split"] == "dev" for s in m["speakers"]}) == len(dev_pool)
    assert len({s for m in manifest if m["split"] == "test" for s in m["speakers"]}) == len(
        test_pool
    )
