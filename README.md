# BW-RUL-PRISM

**Operating-Regime Conditional Kinematics, Asymmetric NASA Prognostic WaveNet-BiGRU, and Conformal Pre-Failure Safety Margins on Official NASA C-MAPSS (`FD001-FD004`)**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint:** Paper #113 ([BW_RUL_PRISM_PREPRINT.pdf](BW_RUL_PRISM_PREPRINT.pdf))
- **License:** CC-BY-4.0 / MIT

## Summary of Locked Official 707-Engine Results (`FD001-FD004`)

All 12 official NASA Ames PCoE C-MAPSS raw files (`train/test/RUL_FD001..FD004.txt`; `709` training engines / `160,359` cycles -> `707` locked official test engines / `104,897` cycles) are SHA-256 pinned in `data/manifest_sha256.json`.

- **Primary Raw Uncapped Official `RUL_FD00*.txt`:**
  - `BW-RUL-PRISM` achieves **`#1` Mean4 RMSE = `17.57` cycles** (`FD001 10.97 / S=177.2` `#1` on both, `FD002 23.77 / S=5,860.9`, `FD003 11.39 / S=215.3`, `FD004 24.17 / S=3,620.7`), Pooled707 RMSE = `21.15`, Total707 NASA PHM08 S-Score = `9,874.1`.
  - Sweeps all `7/7` individual base models (`Ridge`, `BW-RUL-SeqNet`, `1D-CNN/LSTM`, `Tabular-MLP`, `XGBoost`, `LightGBM`, `CatBoost`) on 707-engine paired two-sided Wilcoxon AE (`p <= 3.27e-03`).
- **Canonical Active-Degradation Zone (`Cap125: min(125, RUL_FD00*.txt)`):**
  - `BW-RUL-PRISM` ranks **`#1` of all 9 models** on BOTH **Mean4 RMSE (`10.13` cycles: `9.57 / 10.60 / 9.61 / 10.74`)** AND **Total 707-Engine NASA S-Score (`1,383.1`)** (`p <= 2.38e-03` vs all `7/7` base families).
- **Controlled Multi-Regime Ablation (`Abl_NoRegimeNorm`, `N = 507` `FD002+FD004`):**
  - Strictly train-fit `K = 6` K-Means operating-regime conditional normalization cuts Raw RMSE `25.83 -> 23.97` and Raw NASA S-Score `12,106.0 -> 9,481.6` (`316W-191L`, `p = 3.22e-12`), reducing `FD004` S-Score by **`-39.8%`** (`6,013.5 -> 3,620.7`, `p = 2.05e-12`).
- **Split-Conformal One-Sided `90%` Pre-Failure Safety Margin (`alpha = 0.10`):**
  - Realizes **`88.40%`** (`625/707`) empirical pre-failure safety coverage across all 707 unseen engines with a `10.97%` tighter mean lead cushion (`17.41` vs `19.34` cycles for `1D-CNN/LSTM`).

![BW-RUL-PRISM Dashboard](results/bw_rul_prism_dashboard.png)

## Reproducibility & Offline Verification

1. Place the 12 official NASA Ames C-MAPSS text files (`train/test/RUL_FD001..FD004.txt`) in `data/` (matching `data/manifest_sha256.json`).
2. Run the 6-gate OP-16 verification suite (verifying SHA-256 digests, engine-ID disjointness, bit-exact `0.00e+00` hostile `+1e6` future-cycle corruption invariance, shuffled-RUL null control, and `< 1e-5` offline NPZ replay parity):
   ```bash
   pip install -r requirements.txt
   pytest -v test_cmapss_op16.py
   ```
3. To retrain all 9 models across `FD001-FD004` plus ablations from scratch:
   ```bash
   python run_cmapss_prism.py
   python generate_cmapss_report_and_plots.py
   ```
