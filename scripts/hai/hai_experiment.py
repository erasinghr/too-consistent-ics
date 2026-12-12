"""Paper 1 real-data experiment on HAI 20.07 (design: Paper1_HAI_Experiment_Design.md, approved 6 Dec 2026).

E0  false alarms of a one-sided arm (A) and a two-sided arm (B) on held-out benign data (train2)
E1  noise-free and noise-swept fabrications injected into real benign data (train2)
E2  HAI's own "maintain previous sensor value" (PV) attacks in test1

Calibration on train1 only. Usage: python hai_experiment.py <hai-20.07 folder> <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

SEED = 20261206
SENSORS = ["P1_LIT01", "P1_PIT01", "P1_FT03", "P2_SIT01"]
P1_MEAS = ["P1_FCV01Z", "P1_FCV02Z", "P1_FCV03Z", "P1_FT01", "P1_FT01Z", "P1_FT02", "P1_FT02Z", "P1_FT03",
           "P1_FT03Z", "P1_LCV01Z", "P1_LIT01", "P1_PCV01Z", "P1_PCV02Z", "P1_PIT01", "P1_PIT02", "P1_TIT01", "P1_TIT02"]
P2_MEAS = ["P2_24Vdc", "P2_SIT01", "P2_VT01e", "P2_VXT02", "P2_VXT03", "P2_VYT02", "P2_VYT03"]
LAGS = 5
RIDGE_ALPHA = 1.0
KAPPA = 0.5
W_M = 300          # windowed mean of z (s)
W_LOW = 60         # lower-side window (s)
BLOCK = 60         # block length for episodes (s)
SG_WIN, SG_ORD = 31, 2
SEG = 300          # fabricated segment length (s)
WARM = 1800        # warm-up before onset for injected runs (s)
NOISE_BLOCK = 10
S_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
RUNS = 100
EXCL_MARGIN = 600  # margin around labelled attacks excluded from benign use (s)
TAIL_Q = 0.90
BLOCKS_PER_DAY = 86400 // BLOCK
ARM_FRACTIONS = {"A": {"C": 0.5, "M": 0.5}, "B": {"C": 0.25, "M": 0.25, "V": 0.25, "P": 0.25}}

# PV attacks of HAI 20.07 on the four sensors (technical manual, attack timetable; controller strings containing PV)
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


def load(folder, name):
    df = pd.read_csv(f"{folder}/{name}.csv.gz", sep=";")
    df["time"] = pd.to_datetime(df["time"])
    return df


def group_of(sensor):
    return P1_MEAS if sensor.startswith("P1_") else P2_MEAS


def counterpart(c):
    return c[:-1] if c.endswith("Z") and c.startswith("P1_FT") else (c + "Z" if c.startswith("P1_FT") else None)


def others_of(sensor):
    bad = {sensor, counterpart(sensor)}
    return [c for c in group_of(sensor) if c not in bad]


def design(x, others):
    """Feature matrix rows t >= LAGS: own lags 1..LAGS and current values of the other points."""
    n = len(x)
    cols = [x[LAGS - k:n - k] for k in range(1, LAGS + 1)] + [o[LAGS:] for o in others]
    return np.column_stack(cols), x[LAGS:]


class Predictor:
    def fit(self, x, others):
        X, y = design(x, others)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        Xs = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        A = Xs.T @ Xs + RIDGE_ALPHA * np.eye(Xs.shape[1])
        A[0, 0] -= RIDGE_ALPHA
        self.beta = np.linalg.solve(A, Xs.T @ y)
        self.sigma = float(np.std(y - Xs @ self.beta))
        return self

    def z(self, x, others):
        X, y = design(x, others)
        Xs = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        out = np.full(len(x), np.nan)
        out[LAGS:] = (y - Xs @ self.beta) / self.sigma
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


def rolling_mean(a, w):
    out = np.full(len(a), np.nan)
    v = np.nan_to_num(a)
    c = np.concatenate([[0.0], np.cumsum(v)])
    ok = np.concatenate([[0], np.cumsum(~np.isnan(a))])
    for_end = np.arange(w, len(a) + 1)
    cnt = ok[for_end] - ok[for_end - w]
    m = (c[for_end] - c[for_end - w]) / np.where(cnt == 0, 1, cnt)
    m[cnt < w] = np.nan
    out[w - 1:] = m
    return out


def lower_stats(x, w=W_LOW):
    """Trailing-window variance of the first difference and its lag-1 autocorrelation."""
    d = np.diff(x, prepend=np.nan)
    var = np.full(len(x), np.nan)
    rho = np.full(len(x), np.nan)
    s = pd.Series(d)
    var[:] = s.rolling(w, min_periods=w).var(ddof=1).values
    d1 = s.shift(1)
    rho[:] = s.rolling(w, min_periods=w).corr(d1).values
    rho[var == 0] = np.nan
    return var, rho


class Detector:
    def __init__(self, sensor, train1):
        self.sensor = sensor
        self.others = others_of(sensor)
        x = train1[sensor].values.astype(float)
        oth = [train1[c].values.astype(float) for c in self.others]
        self.pred = Predictor().fit(x, oth)
        var, rho = lower_stats(x)
        self.med_var = float(np.nanmedian(var))
        self.med_rho = float(np.nanmedian(rho))
        self.eps = 1e-6 * self.med_var
        stats = self.stats(x, oth)
        warm = max(W_M, W_LOW) + LAGS
        self.thr, self.tail = {}, {}
        for comp, series in stats.items():
            b = block_max(series[warm:])
            b = b[np.isfinite(b)]
            u = float(np.quantile(b, TAIL_Q))
            exc = b[b > u] - u
            scale = float(exc.mean()) if len(exc) else 0.0
            self.tail[comp] = {"u": u, "scale": scale, "n_blocks": int(len(b)), "max": float(b.max())}
        for arm, fr in ARM_FRACTIONS.items():
            for comp, f in fr.items():
                p = f / BLOCKS_PER_DAY
                t = self.tail[comp]
                self.thr[(arm, comp)] = t["u"] + t["scale"] * np.log((1 - TAIL_Q) / p)

    def stats(self, x, oth):
        z = self.pred.z(x, oth)
        var, rho = lower_stats(x)
        return {
            "C": cusum(z),
            "M": np.abs(rolling_mean(z, W_M)),
            "V": -np.log10((var + self.eps) / self.med_var),
            "P": rho - self.med_rho,
        }

    def alarms(self, stats, arm):
        n = len(stats["C"])
        hit = np.zeros(n, bool)
        first_comp = np.full(n, "", dtype=object)
        for comp in ARM_FRACTIONS[arm]:
            h = np.nan_to_num(stats[comp], nan=-np.inf) > self.thr[(arm, comp)]
            first_comp[h & ~hit] = comp
            hit |= h
        return hit, first_comp


def block_max(a):
    n = len(a) // BLOCK * BLOCK
    with np.errstate(all="ignore"):
        return np.nanmax(a[:n].reshape(-1, BLOCK), axis=1)


def episodes(hit, valid_block):
    nb = len(hit) // BLOCK
    hb = hit[:nb * BLOCK].reshape(nb, BLOCK).any(1)
    hb &= valid_block[:nb]
    ep, prev = 0, False
    for i in range(nb):
        cur = hb[i] and valid_block[i]
        if cur and not prev:
            ep += 1
        prev = cur if valid_block[i] else False
    return ep, int(valid_block[:nb].sum())


def exclusion_mask(df):
    a = df["attack"].values.astype(bool)
    bad = a.copy()
    idx = np.where(a)[0]
    for i in idx[np.r_[True, np.diff(idx) > 1]]:
        bad[max(0, i - EXCL_MARGIN):i] = True
    for i in idx[np.r_[np.diff(idx) > 1, True]]:
        bad[i:i + EXCL_MARGIN + 1] = True
    return bad


def poisson_ci(k, conf=0.95):
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf((1 - conf) / 2, 2 * k) / 2
    hi = chi2.ppf(1 - (1 - conf) / 2, 2 * k + 2) / 2
    return lo, hi


def binom_ci(k, n, conf=0.95):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return lo, hi


def adc_step(x):
    """ADC step of a sensor from training data: modal nonzero sample-to-sample change, refined over multiples 1..5."""
    d = np.abs(np.diff(x))
    d = d[d > 0]
    vc = pd.Series(np.round(d, 4)).value_counts().head(6)
    step = float(min(v for v, c in vc.items() if c >= 0.2 * vc.iloc[0]))   # smallest frequent change
    for _ in range(3):                                                    # refine over multiples 1..5
        k = np.round(d / step)
        sel = (k >= 1) & (k <= 5) & (np.abs(d / step - k) < 0.2)
        step = float(np.median(d[sel] / k[sel]))
    return step


def main(folder, out):
    rng = np.random.default_rng(SEED)
    tr1, tr2, te1, te2 = (load(folder, n) for n in ["train1", "train2", "test1", "test2"])
    res = {"design": "Paper1_HAI_Experiment_Design.md", "seed": SEED, "sensors": {}, "notes": [
        "train2 contains two labelled P1 attacks (2019-11-02 and 2019-11-03, 15:31); they and 600 s either side are "
        "excluded from benign use. Found when labels were inspected, before any detector output was computed."]}
    bad2 = exclusion_mask(tr2)
    for sensor in SENSORS:
        det = Detector(sensor, tr1)
        rs = {"others": det.others, "sigma_residual": det.pred.sigma, "med_var_diff": det.med_var,
              "med_rho1_diff": det.med_rho, "tail": det.tail,
              "thresholds": {f"{a}.{c}": float(v) for (a, c), v in det.thr.items()}}
        # E0: held-out benign false alarms on train2
        x2 = tr2[sensor].values.astype(float)
        oth2 = [tr2[c].values.astype(float) for c in det.others]
        st2 = det.stats(x2, oth2)
        nb = len(x2) // BLOCK
        valid = ~bad2[:nb * BLOCK].reshape(nb, BLOCK).any(1)
        valid[: (max(W_M, W_LOW) + LAGS) // BLOCK + 1] = False
        e0 = {}
        for arm in ["A", "B"]:
            hit, _ = det.alarms(st2, arm)
            k, nvb = episodes(hit, valid)
            days = nvb / BLOCKS_PER_DAY
            lo, hi = poisson_ci(k)
            e0[arm] = {"episodes": k, "days": round(days, 3), "per_day": k / days, "ci95_per_day": [lo / days, hi / days]}
        rs["E0"] = e0
        # E1: injected fabrication into train2
        res_q = adc_step(tr1[sensor].values.astype(float))
        sm2 = savgol_filter(x2, SG_WIN, SG_ORD)
        x1 = tr1[sensor].values.astype(float)
        hf1 = x1 - savgol_filter(x1, SG_WIN, SG_ORD)
        ok = np.ones(len(x2), bool)
        ok[:WARM + LAGS] = False
        ok[len(x2) - SEG - 2 * BLOCK:] = False
        badidx = np.where(bad2)[0]
        for i in badidx:
            ok[max(0, i - SEG - BLOCK):min(len(ok), i + WARM + 1)] = False
        cand = np.where(ok)[0]
        onsets = rng.choice(cand, size=RUNS, replace=False)
        noise_starts = rng.integers(0, len(hf1) - NOISE_BLOCK, size=(RUNS, SEG // NOISE_BLOCK))
        e1 = {}
        for s in ["none"] + S_LEVELS:
            outc = {"A": [], "B": []}
            for r, t0 in enumerate(onsets):
                lo_i, hi_i = t0 - WARM, t0 + SEG + BLOCK
                xs = x2[lo_i:hi_i].copy()
                if s != "none":
                    noise = np.concatenate([hf1[j:j + NOISE_BLOCK] for j in noise_starts[r]])
                    fab = sm2[t0:t0 + SEG] + float(s) * noise
                    x_ref = x2[t0 - 1]   # quantise on the sensor's local ADC lattice
                    xs[WARM:WARM + SEG] = x_ref + np.round((fab - x_ref) / res_q) * res_q
                os_ = [o[lo_i:hi_i] for o in oth2]
                st = det.stats(xs, os_)
                for arm in ["A", "B"]:
                    hit, fc = det.alarms(st, arm)
                    w = hit[WARM:WARM + SEG]
                    if w.any():
                        k = int(np.argmax(w))
                        outc[arm].append((True, k, fc[WARM + k]))
                    else:
                        outc[arm].append((False, None, None))
            summ = {}
            for arm in ["A", "B"]:
                det_ = [o for o in outc[arm] if o[0]]
                k = len(det_)
                lo, hi = binom_ci(k, RUNS)
                comps = pd.Series([o[2] for o in det_]).value_counts().to_dict() if k else {}
                summ[arm] = {"detected": k, "runs": RUNS, "ci95": [lo, hi],
                             "median_delay_s": float(np.median([o[1] for o in det_])) if k else None,
                             "first_component": comps}
            e1[str(s)] = summ
        rs["E1"] = {"adc_step": res_q, "onsets_seed": SEED, "results": e1}
        # E2: HAI PV attacks in test1
        x3 = te1[sensor].values.astype(float)
        oth3 = [te1[c].values.astype(float) for c in det.others]
        st3 = det.stats(x3, oth3)
        a3 = te1["attack"].values.astype(bool)
        idx = np.where(a3)[0]
        starts = idx[np.r_[True, np.diff(idx) > 1]]
        ends = idx[np.r_[np.diff(idx) > 1, True]]
        var3, rho3 = lower_stats(x3)
        e2 = []
        hits = {arm: det.alarms(st3, arm) for arm in ["A", "B"]}
        for aid, when, scen, targets in PV_ATTACKS:
            if sensor not in targets:
                continue
            t_sched = pd.Timestamp(when)
            j = int(np.argmin(np.abs((te1["time"].values[starts] - np.datetime64(t_sched)).astype("timedelta64[s]").astype(float))))
            s0, s1 = int(starts[j]), int(ends[j])
            row = {"attack": aid, "scenario": scen, "start": str(te1["time"].iloc[s0]), "end": str(te1["time"].iloc[s1]),
                   "duration_s": s1 - s0 + 1,
                   "median_var_ratio_in_attack": float(np.nanmedian(var3[s0:s1 + 1]) / det.med_var),
                   "frac_zero_diff_in_attack": float(np.mean(np.diff(x3[s0:s1 + 1]) == 0))}
            for arm in ["A", "B"]:
                hit, fc = hits[arm]
                pre = bool(hit[max(0, s0 - BLOCK):s0].any())
                w = hit[s0:s1 + 1]
                if w.any():
                    k = int(np.argmax(w))
                    row[arm] = {"detected": True, "delay_s": k, "first_component": fc[s0 + k], "in_alarm_before_start": pre}
                else:
                    row[arm] = {"detected": False, "in_alarm_before_start": pre}
            e2.append(row)
        rs["E2"] = e2
        # benign false alarms in the test files (outside attacks +- margin)
        fa = {}
        for name, df in [("test1", te1), ("test2", te2)]:
            xx = df[sensor].values.astype(float)
            oo = [df[c].values.astype(float) for c in det.others]
            st = det.stats(xx, oo)
            bad = exclusion_mask(df)
            nb = len(xx) // BLOCK
            valid = ~bad[:nb * BLOCK].reshape(nb, BLOCK).any(1)
            valid[: (max(W_M, W_LOW) + LAGS) // BLOCK + 1] = False
            fa[name] = {}
            for arm in ["A", "B"]:
                hit, _ = det.alarms(st, arm)
                k, nvb = episodes(hit, valid)
                fa[name][arm] = {"episodes": k, "days": round(nvb / BLOCKS_PER_DAY, 3)}
        rs["test_benign_false_alarms"] = fa
        res["sensors"][sensor] = rs
        print(sensor, "done", flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
