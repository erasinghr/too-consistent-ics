"""Supplementary reporting for the v2 re-analysis (no detector, threshold or data change; reporting only).

S1  false alarms of the lower side alone (V and P at their arm-B thresholds; and V alone) on benign data
S2  paired, threshold-free upper-side check in E1: does the fabrication raise the upper-side statistics (max C,
    max M, mean |z| over the 300 s window) relative to the same window left genuine?
S3  HAI test1/test2 benign data: same as S1, reported separately because the ten-minute exclusion margin may not
    cover process recovery after dense attacks.

Usage: python hai_supplement_v2.py <hai-20.07 folder> <out.json>
"""
import json
import sys

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import chi2

import hai_experiment_v2 as h


def lower_only_fa(det, df, segs, comps):
    k = blocks = alarm_blocks = 0
    for a, b in segs:
        if b - a < h.WARMUP + h.BLOCK:
            continue
        x, o = det._arrays(df, a, b)
        st = det.stats(x, o)
        nb = (b - a - h.WARMUP) // h.BLOCK
        anyb = np.zeros(nb, bool)
        for c in comps:
            hit = np.nan_to_num(st[c], nan=-np.inf) > det.thr[("B", c)]
            anyb |= hit[h.WARMUP:h.WARMUP + nb * h.BLOCK].reshape(nb, h.BLOCK).any(1)
        k += int((anyb & ~np.r_[False, anyb[:-1]]).sum())
        blocks += nb
        alarm_blocks += int(anyb.sum())
    days = blocks / h.BLOCKS_PER_DAY
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    budget = sum(h.ARM_FRACTIONS["B"][c] for c in comps)
    return {"episodes": k, "days": round(days, 3), "per_day": k / days, "ci95_per_day": [lo / days, hi / days],
            "budget_per_day": budget, "alarm_fraction": alarm_blocks / max(blocks, 1)}


def main(folder, out):
    rng = np.random.default_rng(h.SEED)
    tr2, te1, te2 = (h.load(folder, n) for n in ["train2", "test1", "test2"])
    ok2 = h.benign_mask(tr2)
    half = len(tr2) // 2
    cal_mask, host_mask = ok2.copy(), ok2.copy()
    cal_mask[half:] = False
    host_mask[:half] = False
    cal_segs, host_segs = h.runs(cal_mask), h.runs(host_mask)
    res = {"note": "reporting only; same detectors, thresholds, onsets and noise draws as hai_experiment_v2.py", "sensors": {}}
    for sensor in h.SENSORS:
        det = h.Detector(sensor, tr2, cal_segs)
        rs = {}
        for name, df, segs in [("train2_heldout", tr2, host_segs), ("test1_benign", te1, h.runs(h.benign_mask(te1))),
                               ("test2_benign", te2, h.runs(h.benign_mask(te2)))]:
            rs[name] = {"V+P": lower_only_fa(det, df, segs, ["V", "P"]), "V": lower_only_fa(det, df, segs, ["V"])}
        # S2: replicate E1 draws exactly (same RNG sequence as v2)
        step = h.adc_step(np.concatenate([det._arrays(tr2, a, b)[0] for a, b in cal_segs]))
        x2 = tr2[sensor].values.astype(float)
        oth2 = [tr2[c].values.astype(float) for c in det.others]
        sm2 = savgol_filter(x2, h.SG_WIN, h.SG_ORD)
        hf_pieces = [x2[a:b] - savgol_filter(x2[a:b], h.SG_WIN, h.SG_ORD) for a, b in cal_segs]
        pool = np.concatenate([np.arange(len(p) - h.NOISE_BLOCK) + sum(len(q) for q in hf_pieces[:i])
                               for i, p in enumerate(hf_pieces)])
        hf = np.concatenate(hf_pieces)
        cand = np.concatenate([np.arange(a + h.WARM, b - h.SEG - h.BLOCK) for a, b in host_segs
                               if b - a > h.WARM + h.SEG + h.BLOCK])
        onsets = rng.choice(cand, size=h.RUNS, replace=False)
        nstarts = rng.choice(pool, size=(h.RUNS, h.SEG // h.NOISE_BLOCK))
        W = slice(h.WARM, h.WARM + h.SEG)
        base = []
        for t0 in onsets:
            lo, hi = t0 - h.WARM, t0 + h.SEG + h.BLOCK
            st = det.stats(x2[lo:hi], [o[lo:hi] for o in oth2])
            z = det.pred.z(x2[lo:hi], [o[lo:hi] for o in oth2])
            base.append((np.nanmax(st["C"][W]), np.nanmax(st["M"][W]), np.nanmean(np.abs(z[W])),
                         np.nanmin(st["V"][W] * -1), ))
        s2 = {}
        for s in h.S_LEVELS:
            rows = []
            for r, t0 in enumerate(onsets):
                lo, hi = t0 - h.WARM, t0 + h.SEG + h.BLOCK
                xs = x2[lo:hi].copy()
                noise = np.concatenate([hf[j:j + h.NOISE_BLOCK] for j in nstarts[r]])
                ref = x2[t0 - 1]
                xs[h.WARM:h.WARM + h.SEG] = ref + np.round((sm2[t0:t0 + h.SEG] + s * noise - ref) / step) * step
                os_ = [o[lo:hi] for o in oth2]
                st = det.stats(xs, os_)
                z = det.pred.z(xs, os_)
                rows.append((np.nanmax(st["C"][W]), np.nanmax(st["M"][W]), np.nanmean(np.abs(z[W]))))
            rows, b = np.array(rows), np.array(base)[:, :3]
            s2[str(s)] = {"frac_runs_maxC_raised": float(np.mean(rows[:, 0] > b[:, 0] + 1e-9)),
                          "frac_runs_maxM_raised": float(np.mean(rows[:, 1] > b[:, 1] + 1e-9)),
                          "median_ratio_maxC": float(np.median(rows[:, 0] / np.maximum(b[:, 0], 1e-9))),
                          "median_ratio_mean_abs_z": float(np.median(rows[:, 2] / b[:, 2])),
                          "frac_runs_mean_abs_z_raised": float(np.mean(rows[:, 2] > b[:, 2]))}
        rs["paired_upper_side"] = s2
        res["sensors"][sensor] = rs
        print(sensor, "done", flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
