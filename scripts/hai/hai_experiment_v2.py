"""Paper 1 real-data experiment on HAI 20.07 -- v2 (post hoc re-analysis, labelled as such).

Why v2 exists: under the pre-specified design (v1, hai_experiment.py) the detectors were calibrated on train1
(11-15 Sep 2019), but the held-out and attack data (test1 -> train2 -> test2) are one contiguous run seven weeks
later (29 Oct - 6 Nov 2019). The train1 residual model does not transfer (mean residual z of -0.9 to -13.5 on
train2), so both arms alarm continuously on benign data and E1/E2 are uninformative. v1 results are kept.

Changes from v1, made after seeing v1's E0 and before any v2 output:
  1. calibration = first half of train2 (01 Nov 20:00 - 03 Nov 05:30); held-out benign data and injection host =
     second half of train2. Labelled attacks +-600 s are excluded from both halves.
  2. E1 noise for fabrication is block-bootstrapped from the calibration half (the role train1 had in v1).
  3. detector state is reset at the start of every contiguous benign segment (E0) and every analysis window
     (E1, E2), with the warm-up discarded, instead of carrying CUSUM state across excluded attacks.
  4. extra reporting: fraction of benign blocks in alarm, and per-component outcomes.
Everything else (features, ridge alpha, kappa, windows, budgets, tail fit, fabrication recipe, seed) is unchanged.

Usage: python hai_experiment_v2.py <hai-20.07 folder> <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import beta, chi2

SEED = 20261206
SENSORS = ["P1_LIT01", "P1_PIT01", "P1_FT03", "P2_SIT01"]
P1_MEAS = ["P1_FCV01Z", "P1_FCV02Z", "P1_FCV03Z", "P1_FT01", "P1_FT01Z", "P1_FT02", "P1_FT02Z", "P1_FT03",
           "P1_FT03Z", "P1_LCV01Z", "P1_LIT01", "P1_PCV01Z", "P1_PCV02Z", "P1_PIT01", "P1_PIT02", "P1_TIT01", "P1_TIT02"]
P2_MEAS = ["P2_24Vdc", "P2_SIT01", "P2_VT01e", "P2_VXT02", "P2_VXT03", "P2_VYT02", "P2_VYT03"]
LAGS = 5
RIDGE_ALPHA = 1.0
KAPPA = 0.5
W_M = 300
W_LOW = 60
BLOCK = 60
WARMUP = max(W_M, W_LOW) + LAGS          # samples discarded at the start of every segment/window
SG_WIN, SG_ORD = 31, 2
SEG = 300
WARM = 1800
NOISE_BLOCK = 10
S_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
RUNS = 100
EXCL_MARGIN = 600
TAIL_Q = 0.90
BLOCKS_PER_DAY = 86400 // BLOCK
ARM_FRACTIONS = {"A": {"C": 0.5, "M": 0.5}, "B": {"C": 0.25, "M": 0.25, "V": 0.25, "P": 0.25}}
COMPS = ["C", "M", "V", "P"]

PV_ATTACKS = [
    ("A101", "2019-10-29 13:40", "AP12 P1-LC-SP1PV1", ["P1_LIT01"]),
    ("A103", "2019-10-29 15:45", "AP14 P1-LC-CV1PV1", ["P1_LIT01"]),
    ("A107", "2019-10-30 10:35", "AP02 P1-PC-SP1PV1", ["P1_PIT01"]),
    ("A109", "2019-10-30 12:30", "AP04 P1-PC-CV1PV1", ["P1_PIT01"]),
    ("A110", "2019-10-30 14:30", "AP17 P2-SC-SP1PV1", ["P2_SIT01"]),
    ("A114", "2019-10-31 10:30", "AP17 + AP02", ["P2_SIT01", "P1_PIT01"]),
    ("A116", "2019-10-31 13:25", "AP17 P2-SC-SP1PV1", ["P2_SIT01"]),
    ("A117", "2019-10-31 14:30", "AP17 + AP14", ["P2_SIT01", "P1_LIT01"]),
    ("A201", "2019-11-01 09:29", "AP26 + AP12", ["P1_LIT01"]),
    ("A205", "2019-11-01 13:41", "AP03 + AP07 P1-FC-SP1PV1", ["P1_FT03"]),
    ("A207", "2019-11-01 15:31", "AP02 + AP06", ["P1_PIT01"]),
    ("A208", "2019-11-01 16:18", "AP07 P1-FC-SP1PV1", ["P1_FT03"]),
    ("A209", "2019-11-01 17:20", "AP27 + AP02", ["P1_PIT01"]),
]


# ---------------------------------------------------------------- data helpers
def load(folder, name):
    df = pd.read_csv(f"{folder}/{name}.csv.gz", sep=";")
    df["time"] = pd.to_datetime(df["time"])
    return df


def attack_intervals(df):
    a = df["attack"].values.astype(bool)
    idx = np.where(a)[0]
    if len(idx) == 0:
        return []
    st = idx[np.r_[True, np.diff(idx) > 1]]
    en = idx[np.r_[np.diff(idx) > 1, True]]
    return list(zip(st.tolist(), en.tolist()))


def benign_mask(df):
    ok = np.ones(len(df), bool)
    for s, e in attack_intervals(df):
        ok[max(0, s - EXCL_MARGIN):e + EXCL_MARGIN + 1] = False
    return ok


def runs(mask):
    """Half-open [a, b) intervals where mask is True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def group_of(sensor):
    return P1_MEAS if sensor.startswith("P1_") else P2_MEAS


def counterpart(c):
    if not c.startswith("P1_FT"):
        return None
    return c[:-1] if c.endswith("Z") else c + "Z"


def others_of(sensor):
    bad = {sensor, counterpart(sensor)}
    return [c for c in group_of(sensor) if c not in bad]


def adc_step(x):
    d = np.abs(np.diff(x))
    d = d[d > 0]
    vc = pd.Series(np.round(d, 4)).value_counts().head(6)
    step = float(min(v for v, c in vc.items() if c >= 0.2 * vc.iloc[0]))
    for _ in range(3):
        k = np.round(d / step)
        sel = (k >= 1) & (k <= 5) & (np.abs(d / step - k) < 0.2)
        step = float(np.median(d[sel] / k[sel]))
    return step


# ---------------------------------------------------------------- statistics
def design(x, others):
    n = len(x)
    cols = [x[LAGS - k:n - k] for k in range(1, LAGS + 1)] + [o[LAGS:] for o in others]
    return np.column_stack(cols), x[LAGS:]


class Predictor:
    def fit(self, pieces):
        Xs, ys = zip(*[design(x, o) for x, o in pieces])
        X, y = np.vstack(Xs), np.concatenate(ys)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        A = Z.T @ Z + RIDGE_ALPHA * np.eye(Z.shape[1])
        A[0, 0] -= RIDGE_ALPHA
        self.beta = np.linalg.solve(A, Z.T @ y)
        self.sigma = float(np.std(y - Z @ self.beta))
        return self

    def z(self, x, others):
        X, y = design(x, others)
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        out = np.full(len(x), np.nan)
        out[LAGS:] = (y - Z @ self.beta) / self.sigma
        return out


def cusum(z):
    cp = cm = 0.0
    out = np.full(len(z), np.nan)
    for i, v in enumerate(z):
        if np.isnan(v):
            continue
        cp = max(0.0, cp + v - KAPPA)
        cm = max(0.0, cm - v - KAPPA)
        out[i] = max(cp, cm)
    return out


def lower_stats(x, w=W_LOW):
    s = pd.Series(np.diff(x, prepend=np.nan))
    var = s.rolling(w, min_periods=w).var(ddof=1).values
    rho = s.rolling(w, min_periods=w).corr(s.shift(1)).values
    rho = np.where(var == 0, np.nan, rho)
    return var, rho


def block_max(a):
    n = len(a) // BLOCK * BLOCK
    with np.errstate(all="ignore"):
        return np.nanmax(a[:n].reshape(-1, BLOCK), axis=1)


class Detector:
    def __init__(self, sensor, df, segs):
        self.sensor = sensor
        self.others = others_of(sensor)
        pieces = [self._arrays(df, a, b) for a, b in segs]
        self.pred = Predictor().fit(pieces)
        vs, rs, zd = [], [], []
        for x, _ in pieces:
            v, r = lower_stats(x)
            vs.append(v[WARMUP:]); rs.append(r[WARMUP:])
            zd.append(np.diff(x) == 0)
        self.med_var = float(np.nanmedian(np.concatenate(vs)))
        self.med_rho = float(np.nanmedian(np.concatenate(rs)))
        self.frac_zero_diff = float(np.mean(np.concatenate(zd)))
        self.eps = 1e-6 * self.med_var
        bm = {c: [] for c in COMPS}
        for x, o in pieces:
            st = self.stats(x, o)
            for c in COMPS:
                bm[c].append(block_max(st[c][WARMUP:]))
        self.tail, self.thr = {}, {}
        for c in COMPS:
            b = np.concatenate(bm[c])
            b = b[np.isfinite(b)]
            u = float(np.quantile(b, TAIL_Q))
            exc = b[b > u] - u
            self.tail[c] = {"u": u, "scale": float(exc.mean()), "n_blocks": int(len(b)), "max": float(b.max())}
        for arm, fr in ARM_FRACTIONS.items():
            for c, f in fr.items():
                t = self.tail[c]
                self.thr[(arm, c)] = t["u"] + t["scale"] * np.log((1 - TAIL_Q) / (f / BLOCKS_PER_DAY))

    def _arrays(self, df, a, b):
        return (df[self.sensor].values[a:b].astype(float),
                [df[c].values[a:b].astype(float) for c in self.others])

    def stats(self, x, oth):
        z = self.pred.z(x, oth)
        var, rho = lower_stats(x)
        m = pd.Series(z).rolling(W_M, min_periods=W_M).mean().values
        return {"C": cusum(z), "M": np.abs(m),
                "V": -np.log10((var + self.eps) / self.med_var), "P": rho - self.med_rho}

    def comp_hits(self, st, arm):
        return {c: np.nan_to_num(st[c], nan=-np.inf) > self.thr[(arm, c)] for c in ARM_FRACTIONS[arm]}


def first_alarm(ch, lo, hi):
    """First alarm time (relative to lo) in [lo, hi) and the component(s) firing then; plus set of components firing."""
    any_hit = np.zeros(hi - lo, bool)
    fired = []
    for c, h in ch.items():
        w = h[lo:hi]
        any_hit |= w
        if w.any():
            fired.append(c)
    if not any_hit.any():
        return None, [], []
    k = int(np.argmax(any_hit))
    first = [c for c, h in ch.items() if h[lo + k]]
    return k, first, fired


# ---------------------------------------------------------------- experiments
def false_alarms(det, df, segs):
    out = {arm: {"episodes": 0, "alarm_blocks": 0, "blocks": 0, "episodes_by_first_comp": {}} for arm in ARM_FRACTIONS}
    for a, b in segs:
        if b - a < WARMUP + BLOCK:
            continue
        x, o = det._arrays(df, a, b)
        st = det.stats(x, o)
        for arm in ARM_FRACTIONS:
            ch = det.comp_hits(st, arm)
            nb = (b - a - WARMUP) // BLOCK
            blk = {c: h[WARMUP:WARMUP + nb * BLOCK].reshape(nb, BLOCK).any(1) for c, h in ch.items()}
            anyb = np.any(list(blk.values()), axis=0)
            starts = np.where(anyb & ~np.r_[False, anyb[:-1]])[0]
            r = out[arm]
            r["episodes"] += len(starts)
            r["alarm_blocks"] += int(anyb.sum())
            r["blocks"] += nb
            for i in starts:
                key = "+".join(c for c in blk if blk[c][i])
                r["episodes_by_first_comp"][key] = r["episodes_by_first_comp"].get(key, 0) + 1
    for arm, r in out.items():
        days = r["blocks"] / BLOCKS_PER_DAY
        k = r["episodes"]
        lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
        hi = chi2.ppf(0.975, 2 * k + 2) / 2
        r.update(days=round(days, 3), per_day=k / days, ci95_per_day=[lo / days, hi / days],
                 alarm_fraction=r["alarm_blocks"] / max(r["blocks"], 1))
    return out


def binom_ci(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def main(folder, out):
    rng = np.random.default_rng(SEED)
    tr2, te1, te2 = (load(folder, n) for n in ["train2", "test1", "test2"])
    ok2 = benign_mask(tr2)
    half = len(tr2) // 2
    cal_mask, host_mask = ok2.copy(), ok2.copy()
    cal_mask[half:] = False
    host_mask[:half] = False
    cal_segs, host_segs = runs(cal_mask), runs(host_mask)
    res = {"version": "v2 (post hoc; see module docstring)", "seed": SEED,
           "calibration": {"file": "train2", "from": str(tr2["time"].iloc[0]), "to": str(tr2["time"].iloc[half - 1]),
                           "segments": [[str(tr2["time"].iloc[a]), str(tr2["time"].iloc[b - 1])] for a, b in cal_segs]},
           "held_out": {"file": "train2", "from": str(tr2["time"].iloc[half]), "to": str(tr2["time"].iloc[-1]),
                        "segments": [[str(tr2["time"].iloc[a]), str(tr2["time"].iloc[b - 1])] for a, b in host_segs]},
           "sensors": {}}
    for sensor in SENSORS:
        det = Detector(sensor, tr2, cal_segs)
        rs = {"others": det.others, "sigma_residual": det.pred.sigma, "med_var_diff": det.med_var,
              "med_rho1_diff": det.med_rho, "frac_zero_diff": det.frac_zero_diff, "tail": det.tail,
              "thresholds": {f"{a}.{c}": float(v) for (a, c), v in det.thr.items()}}
        # residual check on held-out half
        zs = []
        for a, b in host_segs:
            x, o = det._arrays(tr2, a, b)
            zs.append(det.pred.z(x, o)[WARMUP:])
        zz = np.concatenate(zs)
        zz = zz[~np.isnan(zz)]
        rs["held_out_z"] = {"mean": float(zz.mean()), "sd": float(zz.std()), "acf1": float(np.corrcoef(zz[:-1], zz[1:])[0, 1])}
        # E0
        rs["E0_train2_heldout"] = false_alarms(det, tr2, host_segs)
        rs["E0_test_benign"] = {n: false_alarms(det, df, runs(benign_mask(df))) for n, df in [("test1", te1), ("test2", te2)]}
        # E1
        step = adc_step(np.concatenate([det._arrays(tr2, a, b)[0] for a, b in cal_segs]))
        x2 = tr2[sensor].values.astype(float)
        oth2 = [tr2[c].values.astype(float) for c in det.others]
        sm2 = savgol_filter(x2, SG_WIN, SG_ORD)
        hf_pieces = []
        for a, b in cal_segs:
            xc = x2[a:b]
            hf_pieces.append(xc - savgol_filter(xc, SG_WIN, SG_ORD))
        noise_starts_pool = np.concatenate([np.arange(len(p) - NOISE_BLOCK) + sum(len(q) for q in hf_pieces[:i])
                                            for i, p in enumerate(hf_pieces)])
        hf = np.concatenate(hf_pieces)
        cand = np.concatenate([np.arange(a + WARM, b - SEG - BLOCK) for a, b in host_segs if b - a > WARM + SEG + BLOCK])
        onsets = rng.choice(cand, size=RUNS, replace=False)
        nstarts = rng.choice(noise_starts_pool, size=(RUNS, SEG // NOISE_BLOCK))
        e1 = {}
        for s in ["none"] + S_LEVELS:
            acc = {arm: [] for arm in ARM_FRACTIONS}
            for r, t0 in enumerate(onsets):
                lo, hi = t0 - WARM, t0 + SEG + BLOCK
                xs = x2[lo:hi].copy()
                if s != "none":
                    noise = np.concatenate([hf[j:j + NOISE_BLOCK] for j in nstarts[r]])
                    fab = sm2[t0:t0 + SEG] + float(s) * noise
                    ref = x2[t0 - 1]
                    xs[WARM:WARM + SEG] = ref + np.round((fab - ref) / step) * step
                st = det.stats(xs, [o[lo:hi] for o in oth2])
                for arm in ARM_FRACTIONS:
                    ch = det.comp_hits(st, arm)
                    pre = any(h[WARM - BLOCK:WARM].any() for h in ch.values())
                    k, first, fired = first_alarm(ch, WARM, WARM + SEG)
                    acc[arm].append({"k": k, "first": first, "fired": fired, "pre": pre})
            summ = {}
            for arm, lst in acc.items():
                det_ = [o for o in lst if o["k"] is not None]
                nd = len(det_)
                summ[arm] = {"detected": nd, "runs": RUNS, "ci95": binom_ci(nd, RUNS),
                             "median_delay_s": float(np.median([o["k"] for o in det_])) if nd else None,
                             "by_component": {c: sum(c in o["fired"] for o in lst) for c in ARM_FRACTIONS[arm]},
                             "first_component": pd.Series(["+".join(o["first"]) for o in det_]).value_counts().to_dict() if nd else {},
                             "alarm_in_60s_before_onset": sum(o["pre"] for o in lst)}
            e1[str(s)] = summ
        rs["E1"] = {"adc_step": step, "results": e1}
        # E2
        x3 = te1[sensor].values.astype(float)
        oth3 = [te1[c].values.astype(float) for c in det.others]
        ivs = attack_intervals(te1)
        e2 = []
        for aid, when, scen, targets in PV_ATTACKS:
            if sensor not in targets:
                continue
            t = np.datetime64(pd.Timestamp(when))
            j = int(np.argmin([abs((te1["time"].values[s0] - t) / np.timedelta64(1, "s")) for s0, _ in ivs]))
            s0, s1 = ivs[j]
            prev_end = ivs[j - 1][1] if j > 0 else -10 ** 9
            lo = max(s0 - WARM, prev_end + 1, 0)
            st = det.stats(x3[lo:s1 + 1], [o[lo:s1 + 1] for o in oth3])
            v, r = lower_stats(x3[s0:s1 + 1])
            row = {"attack": aid, "scenario": scen, "start": str(te1["time"].iloc[s0]), "end": str(te1["time"].iloc[s1]),
                   "duration_s": s1 - s0 + 1, "lead_in_s": s0 - lo, "prev_attack_gap_s": int(s0 - prev_end - 1) if j > 0 else None,
                   "median_var_ratio": float(np.nanmedian(v) / det.med_var),
                   "median_rho1_shift": float(np.nanmedian(r) - det.med_rho),
                   "frac_zero_diff": float(np.mean(np.diff(x3[s0:s1 + 1]) == 0))}
            for arm in ARM_FRACTIONS:
                ch = det.comp_hits(st, arm)
                a0 = s0 - lo
                pre = any(h[max(0, a0 - BLOCK):a0].any() for h in ch.values())
                k, first, fired = first_alarm(ch, a0, len(st["C"]))
                row[arm] = {"detected": k is not None, "delay_s": k, "first": first, "fired": fired, "alarm_in_60s_before": pre}
            e2.append(row)
        rs["E2"] = e2
        res["sensors"][sensor] = rs
        print(sensor, "done", flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
