"""Paper 1 confirmation study on HAI 21.03 (pre-specified in Paper1_HAI2103_Confirmation.md, 6 Dec 2026).

Imports the HAI 20.07 v2 code unchanged. Differences: comma-separated CSVs; P2_VT01e is named P2_VT01 in 21.03;
P2_SIT02 (new in 21.03) is not used.

Usage: python hai_confirm_2103.py <path to folder holding hai_experiment_v2.py> <hai-21.03 folder> <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import poisson

sys.path.insert(0, sys.argv[1])
import hai_experiment_v2 as h  # noqa: E402
import hai_supplement_v2 as sup  # noqa: E402

h.P2_MEAS = [c if c != "P2_VT01e" else "P2_VT01" for c in h.P2_MEAS]
REPLICATES = {"R1_train1_July": "train1", "R2_train3_August": "train3"}
H1_MIN, H2_MAX, H3_MIN, H4_ALPHA = 80, 5, 90, 0.05


def load(folder, name):
    df = pd.read_csv(f"{folder}/{name}.csv.gz")
    df["time"] = pd.to_datetime(df["time"])
    return df


def halves(df):
    ok = h.benign_mask(df)
    half = len(df) // 2
    cal, host = ok.copy(), ok.copy()
    cal[half:] = False
    host[:half] = False
    return h.runs(cal), h.runs(host), half


def poisson_p_above(k, days, rate=0.25):
    return float(1.0 - poisson.cdf(k - 1, rate * days)) if k > 0 else 1.0


def e1(det, df, cal_segs, host_segs, rng):
    sensor = det.sensor
    step = h.adc_step(np.concatenate([det._arrays(df, a, b)[0] for a, b in cal_segs]))
    x = df[sensor].values.astype(float)
    oth = [df[c].values.astype(float) for c in det.others]
    sm = savgol_filter(x, h.SG_WIN, h.SG_ORD)
    hp = [x[a:b] - savgol_filter(x[a:b], h.SG_WIN, h.SG_ORD) for a, b in cal_segs]
    pool = np.concatenate([np.arange(len(p) - h.NOISE_BLOCK) + sum(len(q) for q in hp[:i]) for i, p in enumerate(hp)])
    hf = np.concatenate(hp)
    cand = np.concatenate([np.arange(a + h.WARM, b - h.SEG - h.BLOCK) for a, b in host_segs
                           if b - a > h.WARM + h.SEG + h.BLOCK])
    onsets = rng.choice(cand, size=h.RUNS, replace=False)
    nstarts = rng.choice(pool, size=(h.RUNS, h.SEG // h.NOISE_BLOCK))
    W = slice(h.WARM, h.WARM + h.SEG)
    base, out = [], {}
    for s in ["none"] + h.S_LEVELS:
        cnt = {"A": 0, "B": 0, "V": 0, "P": 0, "C": 0, "M": 0, "A_pre": 0}
        paired = []
        for r, t0 in enumerate(onsets):
            lo, hi = t0 - h.WARM, t0 + h.SEG + h.BLOCK
            xs = x[lo:hi].copy()
            if s != "none":
                noise = np.concatenate([hf[j:j + h.NOISE_BLOCK] for j in nstarts[r]])
                ref = x[t0 - 1]
                xs[W] = ref + np.round((sm[t0:t0 + h.SEG] + float(s) * noise - ref) / step) * step
            os_ = [o[lo:hi] for o in oth]
            st = det.stats(xs, os_)
            z = det.pred.z(xs, os_)
            chA, chB = det.comp_hits(st, "A"), det.comp_hits(st, "B")
            cnt["A"] += any(v[W].any() for v in chA.values())
            cnt["A_pre"] += any(v[h.WARM - h.BLOCK:h.WARM].any() for v in chA.values())
            cnt["B"] += any(v[W].any() for v in chB.values())
            for c in ["V", "P", "C", "M"]:
                cnt[c] += bool(chB[c][W].any())
            m = (np.nanmax(st["C"][W]), np.nanmean(np.abs(z[W])))
            if s == "none":
                base.append(m)
            else:
                paired.append(m)
        row = dict(cnt)
        if s != "none":
            p, b = np.array(paired), np.array(base)
            row["frac_mean_abs_z_lowered"] = float(np.mean(p[:, 1] < b[:, 1]))
            row["median_ratio_mean_abs_z"] = float(np.median(p[:, 1] / b[:, 1]))
            row["frac_maxC_raised"] = float(np.mean(p[:, 0] > b[:, 0] + 1e-9))
        out[str(s)] = row
    return {"adc_step": step, "results": out}


def e2(det, df):
    x = df[det.sensor].values.astype(float)
    oth = [df[c].values.astype(float) for c in det.others]
    proc = "attack_P1" if det.sensor.startswith("P1_") else "attack_P2"
    ivs = h.attack_intervals(df)
    rows = []
    for j, (s0, s1) in enumerate(ivs):
        if not df[proc].values[s0:s1 + 1].any():
            continue
        prev_end = ivs[j - 1][1] if j > 0 else -10 ** 9
        lo = max(s0 - h.WARM, prev_end + 1, 0)
        st = det.stats(x[lo:s1 + 1], [o[lo:s1 + 1] for o in oth])
        v, _ = h.lower_stats(x[s0:s1 + 1])
        a0 = s0 - lo
        chA, chB = det.comp_hits(st, "A"), det.comp_hits(st, "B")
        rows.append({"start": str(df["time"].iloc[s0]), "duration_s": s1 - s0 + 1, "lead_in_s": a0,
                     "median_var_ratio": float(np.nanmedian(v) / det.med_var),
                     "V_fired": bool(chB["V"][a0:].any()),
                     "C_or_M_fired": bool(chA["C"][a0:].any() or chA["M"][a0:].any()),
                     "C_or_M_in_alarm_60s_before": bool(chA["C"][max(0, a0 - h.BLOCK):a0].any()
                                                        or chA["M"][max(0, a0 - h.BLOCK):a0].any())})
    return rows


def main(folder, out):
    data = {n: load(folder, n) for n in ["train1", "train2", "train3", "test2", "test3"]}
    res = {"design": "Paper1_HAI2103_Confirmation.md (pre-specified)", "seed": h.SEED, "replicates": {}}
    for rep, fname in REPLICATES.items():
        df = data[fname]
        cal_segs, host_segs, half = halves(df)
        rng = np.random.default_rng(h.SEED)
        rr = {"calibration": [str(df["time"].iloc[0]), str(df["time"].iloc[half - 1])],
              "held_out": [str(df["time"].iloc[half]), str(df["time"].iloc[-1])], "sensors": {}}
        for sensor in h.SENSORS:
            det = h.Detector(sensor, df, cal_segs)
            rs = {"others": det.others, "thresholds": {f"{a}.{c}": float(v) for (a, c), v in det.thr.items()},
                  "med_var_diff": det.med_var, "frac_zero_diff": det.frac_zero_diff}
            zs = np.concatenate([det.pred.z(*det._arrays(df, a, b))[h.WARMUP:] for a, b in host_segs])
            zs = zs[~np.isnan(zs)]
            rs["held_out_z"] = {"mean": float(zs.mean()), "sd": float(zs.std()),
                                "acf1": float(np.corrcoef(zs[:-1], zs[1:])[0, 1])}
            rs["E0_arms"] = h.false_alarms(det, df, host_segs)
            vfa = sup.lower_only_fa(det, df, host_segs, ["V"])
            vfa["p_above_budget"] = poisson_p_above(vfa["episodes"], vfa["days"])
            rs["E0_V"] = vfa
            rs["E0_VP"] = sup.lower_only_fa(det, df, host_segs, ["V", "P"])
            rs["E1"] = e1(det, df, cal_segs, host_segs, rng)
            r0, r1 = rs["E1"]["results"]["0.0"], rs["E1"]["results"]["1.0"]
            rs["verdict"] = {"H1": r0["V"] >= H1_MIN, "H2": r1["V"] <= H2_MAX,
                             "H3": r0["frac_mean_abs_z_lowered"] * 100 >= H3_MIN,
                             "H4": vfa["p_above_budget"] >= H4_ALPHA}
            if rep.startswith("R1"):
                rs["V_transfer_weeks_later"] = {n: sup.lower_only_fa(det, data[n], h.runs(h.benign_mask(data[n])), ["V"])
                                                for n in ["train2", "train3"]}
                rs["E2"] = {n: e2(det, data[n]) for n in ["test2", "test3"]}
            rr["sensors"][sensor] = rs
            print(rep, sensor, rs["verdict"], flush=True)
        res["replicates"][rep] = rr
    cells = [rs["verdict"] for rr in res["replicates"].values() for rs in rr["sensors"].values()]
    n1, n2, n3 = (sum(c[k] for c in cells) for k in ["H1", "H2", "H3"])
    partial = any(sum(rs["verdict"]["H1"] and rs["verdict"]["H2"] for rs in rr["sensors"].values()) >= 3
                  for rr in res["replicates"].values())
    res["overall"] = {"H1_cells": n1, "H2_cells": n2, "H3_cells": n3, "H4_cells": sum(c["H4"] for c in cells),
                      "verdict": "replicates" if (n1 >= 7 and n2 == 8 and n3 >= 7)
                      else ("partially replicates" if partial else "does not replicate")}
    print(res["overall"])
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3])
