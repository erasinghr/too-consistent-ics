# Real-data evaluation on HAI (Section 6.5 of the paper)

This folder's scripts test whether the lower-side variance test still works on real sensor data, using the public HAI dataset. They need no plant model, no Docker stack and none of the Zenodo data.

## Data

HAI is published at https://github.com/icsdataset/hai (licence CC BY-SA 4.0 per its README). It is not redistributed here.

HAI 20.07 and HAI 21.03 are stored in that repository as plain `.csv.gz` files. Newer versions use Git LFS and are not needed. A normal clone is enough:

```bash
git clone https://github.com/icsdataset/hai.git ../hai     # analysed at commit 2a814cebc9a66b06c9e5cd545e2d72e65d383737
```

SHA-256 of the files analysed:

```
376e8288a5e3cf69bc5c506f75d6fb9cebb30ff43326c60ed675ccea37700844  hai-20.07/train1.csv.gz
30caafaeba9736238fe746a780c0baf3aa71ee7bcf494fb3daf721128ad7fdde  hai-20.07/train2.csv.gz
68cc18af44efcd756e9eaaa81790855836e8aee3f2ce9c4d9dd95a0ada36c2e4  hai-20.07/test1.csv.gz
427841d8240d5fa557fb28ed58da21bb93d0a3c2b30e43b82ab2d816330185e2  hai-20.07/test2.csv.gz
fdd0162315b32817ba665e2cc8990eb09c47c4edc29683a86b11dc9df062b3a9  hai-21.03/train1.csv.gz
c330af06a24f5fe3df864dddc0e9cbbbfd27db2e005bd32dc8ab3eb2ab356337  hai-21.03/train2.csv.gz
de09120c617bad5f4f3cab86705137fe7ced4b1123fb67ffdf67fd645f3d1b8f  hai-21.03/train3.csv.gz
c5572e0ed19906107ceb56c4b4f40e165153fc7ba87b3506230d53d2478c29bb  hai-21.03/test2.csv.gz
bff835894baff0c73871bc01ece4f5cf759d455a049e808b012128767420caaf  hai-21.03/test3.csv.gz
```

## Running

Requirements: Python 3 with numpy, pandas and scipy. Each script takes under a minute.

```bash
python scripts/hai/hai_experiment.py     ../hai/hai-20.07 reports/hai/results_hai_v1.json
python scripts/hai/hai_experiment_v2.py  ../hai/hai-20.07 reports/hai/results_hai_v2.json
python scripts/hai/hai_supplement_v2.py  ../hai/hai-20.07 reports/hai/results_hai_v2_supplement.json
python scripts/hai/hai_confirm_2103.py   scripts/hai ../hai/hai-21.03 reports/hai/results_hai2103_confirm.json
```

All randomness uses seed 20261206. Re-running these four commands reproduced the four released report files byte for byte.

## What each analysis is, in the order it was done

1. **`hai_experiment.py` — the analysis as pre-specified (HAI 20.07).**
   - Sensors: P1_LIT01, P1_PIT01, P1_FT03, P2_SIT01.
   - Calibration: `train1`.
   - Held-out benign data and injection host: `train2`.
   - Upper side: C and M on the standardised residual of a ridge-regularised linear predictor (the sensor's own five lags plus the other measured points of its process).
   - Lower side: V, the variance of the first difference over 60 s relative to its benign median, fires low; P, the lag-1 autocorrelation of the first difference relative to its benign median, fires high.
   - Budget: one false-alarm episode per day per arm and sensor, with thresholds from an exponential-tail fit.
   - Fabrication: a 300 s segment replaced by a Savitzky–Golay smooth of the true signal (31 s, order 2), plus s times a 10 s block bootstrap of the benign high-frequency component, quantised on the sensor's converter lattice, with s in {0, 0.25, 0.5, 0.75, 1, 1.5, 2}.
   - Result: uninformative. `train1` (11–15 Sep 2019) was recorded seven weeks before `test1`, `train2` and `test2`, which form one continuous run (29 Oct – 6 Nov 2019). The predictor did not transfer, and both arms alarmed almost continuously on held-out benign data.

2. **`hai_experiment_v2.py` — the repetition (post hoc, HAI 20.07).**
   - Calibration moved to the first half of `train2`; the second half is held out.
   - The bootstrap noise is drawn from the calibration half.
   - Detector state is reset per benign segment and per window.
   - Everything else is unchanged.
   - The two labelled attacks inside `train2` are excluded, with 600 s either side, from both runs.

3. **`hai_supplement_v2.py` — reporting only.**
   - False alarms of the lower side alone.
   - A paired, threshold-free check of whether the fabrication raises the upper-side statistics.

4. **`hai_confirm_2103.py` — the confirmation (HAI 21.03).**
   - Imports the v2 code unchanged and runs it once on two periods: R1, `train1` (July 2020), and R2, `train3` (August 2020). Each is split into halves, calibration and held out.
   - Pass criteria, written down before the run:
     - V detects at least 80 of 100 noise-free fabrications (s = 0).
     - V detects at most 5 of 100 at matched noise (s = 1).
     - The fabrication lowers the mean absolute residual in at least 90 of 100 runs.
     - V false alarms on held-out data are not significantly above 0.25 per day.
   - Verdict: all criteria were met in all eight sensor–period cells.

## Report files

| File | Contents |
|---|---|
| `reports/hai/results_hai_v1.json` | analysis 1 (pre-specified, uninformative) |
| `reports/hai/results_hai_v2.json` | analysis 2: false alarms, injected fabrications, HAI's own attacks |
| `reports/hai/results_hai_v2_supplement.json` | analysis 3 |
| `reports/hai/results_hai2103_confirm.json` | analysis 4, with the per-cell verdicts and the overall verdict |
