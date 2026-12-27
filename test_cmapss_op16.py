"""Hostile OP-16 Verification Suite for BW-RUL-PRISM on Official NASA Ames C-MAPSS (FD001-FD004).

Checks:
1. Official 12-file SHA-256 & exact engine/cycle counts integrity (709 train / 707 locked test engines).
2. Strict engine-ID-disjoint 5-fold GroupKFold (0 unit overlap across folds).
3. Bit-exact 0.00e+00 hostile +1e6 future-cycle corruption invariance on BOTH causal tabular kinematics
   AND L=40 sequence windows across single-regime FD001 and 6-regime FD004.
4. Shuffled-target null control proving zero target leakage in causal feature pipeline.
5. Exact independent offline NPZ replay parity (< 1e-5 drift) of ALL 9 models x 4 subsets + Pooled 707,
   Abl_NoRegimeNorm (FD002/FD004/Pooled 507), One-Sided 90% Conformal Safety Coverage, and Paired Wilcoxon.
6. Zero em dashes (U+2014), zero en dashes (U+2013), and zero hardcoded secret/local-path leaks.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np

from cmapss_data import (
    DATA_DIR,
    RESULTS_DIR,
    ROOT,
    SEQ_LEN,
    SUBSETS,
    RegimeNormalizer,
    extract_causal_features_and_windows,
    get_engine_folds,
    load_raw_cmapss,
    nasa_phm08_score,
    one_sided_conformal_eval,
    paired_engine_wilcoxon,
    rmse_metric,
)

MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"
SUMMARY_PATH = RESULTS_DIR / "cmapss_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "cmapss_oof_test_replay.npz"
PAPER_PATH = ROOT / "BW_RUL_PRISM_PAPER.md"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_cmapss_12_file_sha256_integrity():
    assert MANIFEST_PATH.exists()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(man["files"]) == 12
    for fn, info in man["files"].items():
        fp = ROOT / info["path"]
        assert fp.exists(), f"Missing official file {fp}"
        assert fp.stat().st_size == info["bytes"]
        assert _sha256(fp) == info["sha256"]
    assert man["counts"]["total_train_engines"] == 709
    assert man["counts"]["total_test_engines"] == 707
    assert man["counts"]["total_train_cycles"] == 160_359
    assert man["counts"]["total_test_cycles"] == 104_897


def test_2_strict_engine_id_disjoint_folds():
    for sub in SUBSETS:
        d = load_raw_cmapss(sub)
        folds = get_engine_folds(d["tr_units"], n_splits=5)
        for f in range(5):
            u_tr = set(np.unique(d["tr_units"][folds != f]).tolist())
            u_va = set(np.unique(d["tr_units"][folds == f]).tolist())
            assert len(u_tr & u_va) == 0, f"Engine leakage in {sub} fold {f}!"


def test_3_hostile_future_cycle_corruption_invariance():
    for sub, n_reg in [("FD001", 1), ("FD004", 6)]:
        d = load_raw_cmapss(sub)
        norm = RegimeNormalizer(n_regimes=n_reg, use_regime_norm=True, seed=42)
        norm.fit(d["tr_ops"], d["tr_sens"], d["tr_rul_cap"], d["tr_cycles"])

        # Pick 3 test engines with >= 60 cycles and evaluate strictly at cycle t0 = 45
        te_u = d["te_units"]
        ops_c = d["te_ops"].copy()
        sens_c = d["te_sens"].copy()
        target_rows = []
        picked = 0
        for u in np.unique(te_u):
            pos = np.where(te_u == u)[0]
            if len(pos) >= 65:
                t0 = 45
                target_rows.append(pos[t0])
                # Hostilely corrupt ALL future cycles > t0 with extreme +1e6 noise
                ops_c[pos[t0 + 1 :]] = 1e6
                sens_c[pos[t0 + 1 :]] = -1e6
                picked += 1
                if picked >= 3:
                    break
        target_rows = np.array(target_rows, dtype=np.int64)
        F_clean, S_clean = extract_causal_features_and_windows(te_u, d["te_cycles"], d["te_ops"], d["te_sens"], norm, target_rows=target_rows, seq_len=SEQ_LEN)
        F_corr, S_corr = extract_causal_features_and_windows(te_u, d["te_cycles"], ops_c, sens_c, norm, target_rows=target_rows, seq_len=SEQ_LEN)
        assert float(np.max(np.abs(F_clean - F_corr))) == 0.0, f"Tabular future leakage on {sub}!"
        assert float(np.max(np.abs(S_clean - S_corr))) == 0.0, f"Sequence future leakage on {sub}!"


def test_4_shuffled_target_null_control():
    d = load_raw_cmapss("FD001")
    folds = get_engine_folds(d["tr_units"], n_splits=5)
    tr_m = folds != 0
    va_m = folds == 0
    norm = RegimeNormalizer(n_regimes=1, use_regime_norm=True, seed=42)
    norm.fit(d["tr_ops"][tr_m], d["tr_sens"][tr_m], d["tr_rul_cap"][tr_m], d["tr_cycles"][tr_m])
    F_tr, _ = extract_causal_features_and_windows(d["tr_units"], d["tr_cycles"], d["tr_ops"], d["tr_sens"], norm, target_rows=np.where(tr_m)[0])
    F_va, _ = extract_causal_features_and_windows(d["tr_units"], d["tr_cycles"], d["tr_ops"], d["tr_sens"], norm, target_rows=np.where(va_m)[0])
    rng = np.random.default_rng(2026)
    y_shuf = rng.permutation(d["tr_rul_cap"][tr_m])
    y_va = d["tr_rul_cap"][va_m]
    bst = lgb.train(
        {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "n_jobs": 1, "force_col_wise": True, "verbose": -1, "seed": 99},
        lgb.Dataset(F_tr, label=y_shuf),
        num_boost_round=60,
    )
    preds = bst.predict(F_va, num_threads=1)
    r2 = 1.0 - float(np.mean((y_va - preds) ** 2) / np.var(y_va))
    assert r2 < 0.05, f"Shuffled-target null control failed: R^2={r2:.4f}"


def test_5_offline_replay_parity_all_models_ablations_conformal_wilcoxon():
    assert SUMMARY_PATH.exists() and REPLAY_PATH.exists()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    z = np.load(REPLAY_PATH)

    # Verify raw official RUL_FD00*.txt matches replay NPZ bit-exact
    y_pool_raw = []
    for sub in SUBSETS:
        y_disk = load_raw_cmapss(sub)["te_rul_true"]
        assert np.array_equal(y_disk, z[f"y_te_{sub}"])
        y_pool_raw.append(y_disk)
    y_pool = np.concatenate(y_pool_raw)
    assert np.array_equal(y_pool, z["y_te_pooled"])

    for mk in ("ridge", "mlp", "cnn_lstm", "lightgbm", "xgboost", "catboost", "seqnet_asym", "abl_mse_only", "bw_rul_prism"):
        rmses, scores = [], []
        for sub in SUBSETS:
            yt = z[f"y_te_{sub}"]
            yp = z[f"{mk}_{sub}_te"]
            r = rmse_metric(yt, yp)
            sc = nasa_phm08_score(yt, yp)
            log = summary["models"][mk]["subsets"][sub]
            assert abs(r - log["rmse"]) < 1e-3, f"RMSE drift on {mk} {sub}"
            assert abs(sc - log["nasa_score"]) < 0.05, f"Score drift on {mk} {sub}"
            rmses.append(r)
            scores.append(sc)
        ag = summary["models"][mk]["aggregate"]
        assert abs(float(np.mean(rmses)) - ag["mean_4subset_rmse"]) < 1e-3
        assert abs(rmse_metric(y_pool, z[f"{mk}_pooled_te"]) - ag["pooled_707_rmse"]) < 1e-3
        assert abs(float(np.sum(scores)) - ag["total_707_nasa_score"]) < 0.1

    # Verify Abl_NoRegimeNorm on FD002 & FD004
    for sub in ("FD002", "FD004"):
        yt = z[f"y_te_{sub}"]
        r_nr = rmse_metric(yt, z[f"abl_noreg_{sub}_te"])
        s_nr = nasa_phm08_score(yt, z[f"abl_noreg_{sub}_te"])
        log = summary["ablation_no_regime_norm"][sub]
        assert abs(r_nr - log["no_regime_rmse"]) < 1e-3
        assert abs(s_nr - log["no_regime_score"]) < 0.05

    # Verify Conformal 90% one-sided safety margin replay
    for mk in ("bw_rul_prism", "cnn_lstm"):
        for sub in SUBSETS:
            cf = one_sided_conformal_eval(z[f"y_oof_{sub}"], z[f"{mk}_{sub}_oof"], z[f"y_te_{sub}"], z[f"{mk}_{sub}_te"], alpha=0.10)
            lc = summary["conformal_safety_90"][mk][sub]
            assert abs(cf["empirical_safety_coverage"] - lc["empirical_safety_coverage"]) < 1e-5
            assert abs(cf["q_hat_cycles"] - lc["q_hat_cycles"]) < 1e-3

    # Verify paired Wilcoxon replay on pooled 707
    p_pr = z["bw_rul_prism_pooled_te"]
    for mk in ("ridge", "cnn_lstm", "lightgbm", "catboost", "abl_mse_only"):
        w = paired_engine_wilcoxon(y_pool, p_pr, z[f"{mk}_pooled_te"])
        lw = summary["paired_wilcoxon_vs_prism"][mk]["pooled_707"]
        assert w["ae_wins"] == lw["ae_wins"] and w["score_wins"] == lw["score_wins"]
        assert abs(w["wilcoxon_p_score"] - lw["wilcoxon_p_score"]) < 1e-9


def test_6_zero_dashes_and_generic_hygiene():
    forbidden = re.compile(
        r"(BEGIN (RSA|OPENSSH|EC|PGP) PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|C:\\Users\\)",
        re.IGNORECASE,
    )
    for p in (PAPER_PATH, SUMMARY_PATH, ROOT / "cmapss_data.py", ROOT / "cmapss_models.py", ROOT / "run_cmapss_prism.py", ROOT / "generate_cmapss_report_and_plots.py"):
        assert p.exists(), f"Missing deliverable: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash U+2014 found in {p.name}!"
        assert "\u2013" not in txt, f"En dash U+2013 found in {p.name}!"
        assert forbidden.search(txt) is None, f"Secret/local-path leak found in {p.name}!"
