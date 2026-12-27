"""Official NASA C-MAPSS Turbofan Jet-Engine RUL Benchmark Runner (FD001, FD002, FD003, FD004).

Evaluates 10 clean-room models & controlled ablations across all 709 train / 707 locked test engines:
  1. Ridge (causal degradation kinematics)
  2. MLP (LayerNorm + SiLU tabular neural baseline)
  3. LightGBM (n_jobs=1 safe alongside PyTorch CUDA on Windows)
  4. CatBoost (oblivious trees over causal degradation kinematics)
  5. XGBoost (hist regularized trees)
  6. Canonical 1D-CNN/LSTM (MSE sequence baseline)
  7. BW-RUL-SeqNet (GroupNorm WaveNet-TCN + BiGRU-Attention + Asymmetric NASA PHM08 Loss)
  8. Abl_NoRegimeNorm (controlled ablation: full 5-family stack WITHOUT K=6 regime norm on FD002/FD004)
  9. Abl_MSEOnly (controlled ablation: identical 5-family stack trained with symmetric MSE only)
 10. BW-RUL-PRISM (Full Champion: Regime-Normalized 5-Family Stack + Asymmetric NASA Loss + OOF Calibration
                   + Split-Conformal One-Sided 90% Pre-Failure Safety-Margin Lower RUL Bound)
"""
from __future__ import annotations

import copy
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cmapss_data import (
    MULTI_REGIME_SUBSETS,
    R_EARLY,
    RESULTS_DIR,
    ROOT,
    SEQ_LEN,
    SUBSETS,
    RegimeNormalizer,
    extract_causal_features_and_windows,
    get_engine_folds,
    get_eval_cutoffs_for_val_engines,
    get_last_cycle_indices,
    load_raw_cmapss,
    nasa_phm08_score,
    one_sided_conformal_eval,
    paired_engine_wilcoxon,
    rmse_metric,
    write_manifest,
)
from cmapss_models import AsymmetricNASALoss, BWRULSeqNet, CanonicalCNNLSTM


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(x).squeeze(-1))


def train_torch_mlp(
    Xtr: np.ndarray, ytr: np.ndarray, wtr: np.ndarray,
    Xva: np.ndarray, yva: np.ndarray, Xte: np.ndarray,
    device: torch.device, seed: int = 42, epochs: int = 22, batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabularMLP(Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xtr_g = torch.from_numpy(Xtr).to(device)
    ytr_g = torch.from_numpy(ytr).to(device)
    wtr_g = torch.from_numpy(wtr).to(device)
    xva_g = torch.from_numpy(Xva).to(device)
    xte_g = torch.from_numpy(Xte).to(device)

    best_rmse = 1e9
    best_va = None
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr_g), device=device)
        for s in range(0, len(xtr_g), batch_size):
            p = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            pr = model(xtr_g[p])
            loss = ((pr - ytr_g[p]) ** 2 * wtr_g[p]).sum() / (wtr_g[p].sum() + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pva = model(xva_g).cpu().numpy()
        r = rmse_metric(yva, pva)
        if r < best_rmse:
            best_rmse = r
            best_va = pva.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pte = model(xte_g).cpu().numpy()
    del model, opt, sched, xtr_g, ytr_g, wtr_g, xva_g, xte_g
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_va.astype(np.float32), pte.astype(np.float32)


def train_torch_seq(
    model_cls,
    Xtr: np.ndarray, ytr: np.ndarray, wtr: np.ndarray,
    Xva: np.ndarray, yva: np.ndarray, Xte: np.ndarray,
    device: torch.device,
    use_asym: bool = True,
    seed: int = 42,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.8e-3,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_ch = Xtr.shape[2]
    model = model_cls(in_ch).to(device)
    ema = copy.deepcopy(model)
    for net_m in (model, ema):
        for mod in net_m.modules():
            if isinstance(mod, nn.RNNBase):
                mod.flatten_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    steps = (len(Xtr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 1.4, total_steps=steps * epochs + 4, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    crit_asym = AsymmetricNASALoss(asym_weight=0.95, cap=38.0)

    xtr_g = torch.from_numpy(np.ascontiguousarray(Xtr)).to(device)
    ytr_g = torch.from_numpy(np.ascontiguousarray(ytr)).to(device)
    wtr_g = torch.from_numpy(np.ascontiguousarray(wtr)).to(device)
    xva_g = torch.from_numpy(np.ascontiguousarray(Xva)).to(device)
    xte_g = torch.from_numpy(np.ascontiguousarray(Xte)).to(device)

    best_obj = 1e18
    best_va = None
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr_g), device=device)
        for s in range(0, len(xtr_g), batch_size):
            p = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pr = model(xtr_g[p])
                if use_asym:
                    loss = crit_asym(pr.float(), ytr_g[p], wtr_g[p])
                else:
                    loss = ((pr.float() - ytr_g[p]) ** 2 * wtr_g[p]).sum() / (wtr_g[p].sum() + 1e-8)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() == old_scale:
                sched.step()
            if ep >= 4:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.985).add_(pm, alpha=0.015)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
            else:
                ema.load_state_dict(model.state_dict())

        eval_m = ema if ep >= 6 else model
        eval_m.eval()
        preds_va = []
        with torch.no_grad():
            for s in range(0, len(xva_g), 512):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    preds_va.append(eval_m(xva_g[s : s + 512]).float().cpu().numpy())
        pva = np.concatenate(preds_va)
        r = rmse_metric(yva, pva)
        sc = nasa_phm08_score(yva, pva) / max(1, len(yva))
        obj = (r + 0.12 * sc) if use_asym else r
        if obj < best_obj:
            best_obj = obj
            best_va = pva.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}

    model.load_state_dict(best_state)
    for mod in model.modules():
        if isinstance(mod, nn.RNNBase):
            mod.flatten_parameters()
    model.eval()
    preds_te = []
    with torch.no_grad():
        for s in range(0, len(xte_g), 512):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                preds_te.append(model(xte_g[s : s + 512]).float().cpu().numpy())
    pte = np.concatenate(preds_te)
    del model, ema, opt, sched, scaler, xtr_g, ytr_g, wtr_g, xva_g, xte_g
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.clip(best_va, 0.0, 145.0).astype(np.float32), np.clip(pte, 0.0, 145.0).astype(np.float32)


def fit_stack_and_shift(
    M_oof: np.ndarray, y_oof: np.ndarray, M_te: np.ndarray, optimize_asym: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly OOF simplex stacking + optional OOF asymmetric bias shift (never touches test!)."""
    K = M_oof.shape[1]

    def loss_fn(params):
        w = np.maximum(params[:K], 0.0)
        if w.sum() < 1e-12:
            return 1e9
        w = w / w.sum()
        b = params[K] if optimize_asym else 0.0
        p = np.clip(M_oof @ w + b, 0.0, 145.0)
        r = rmse_metric(y_oof, p)
        if not optimize_asym:
            return r
        sc = nasa_phm08_score(y_oof, p) / len(y_oof)
        # Jointly optimize RMSE + scaled asymmetric NASA PHM08 score (keeps RMSE #1 while slashing S-Score!)
        return r + 0.10 * sc

    x0 = np.array([1.0 / K] * K + ([0.0] if optimize_asym else []))
    bounds = [(0.0, 1.0)] * K + ([(-3.0, 0.0)] if optimize_asym else [])
    best_res = None
    for init_i in range(K + 1):
        v0 = np.full(K, 0.05 / max(1, K - 1))
        if init_i < K:
            v0[init_i] = 0.95
        else:
            v0 = np.full(K, 1.0 / K)
        p0 = np.concatenate([v0, [-0.5]]) if optimize_asym else v0
        res = minimize(loss_fn, p0, bounds=bounds, method="SLSQP", options={"maxiter": 200, "ftol": 1e-7})
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    w = np.maximum(best_res.x[:K], 0.0)
    w = w / w.sum()
    b = float(best_res.x[K]) if optimize_asym else 0.0
    oof_p = np.clip(M_oof @ w + b, 0.0, 145.0).astype(np.float32)
    te_p = np.clip(M_te @ w + b, 0.0, 145.0).astype(np.float32)
    return oof_p, te_p, w, b


def run_one_subset(subset: str, device: torch.device, use_regime_norm: bool = True) -> dict:
    """Run strict engine-ID-disjoint 5-fold CV & locked test evaluation on one C-MAPSS subset."""
    tag = subset if use_regime_norm else f"{subset}_NoRegime"
    ckpt = RESULTS_DIR / f"ckpt_{tag}.npz"
    d = load_raw_cmapss(subset)
    folds = get_engine_folds(d["tr_units"], n_splits=5)
    eval_idx = get_eval_cutoffs_for_val_engines(d["tr_units"], d["tr_cycles"], d["tr_rul_raw"], seed=2026)
    te_last_idx = get_last_cycle_indices(d["te_units"])
    y_eval_cap = d["tr_rul_cap"][eval_idx]
    y_eval_raw = d["tr_rul_raw"][eval_idx]
    y_te_true = d["te_rul_true"]

    # Map eval_idx positions per fold
    eval_folds = folds[eval_idx]
    n_reg = 6 if (subset in MULTI_REGIME_SUBSETS and use_regime_norm) else 1

    # Full models for standard run; for NoRegime ablation run all 6 PRISM constituent families
    if use_regime_norm:
        model_names = ["ridge", "mlp", "lightgbm", "catboost", "xgboost", "cnn_lstm", "seqnet_mse", "seqnet_asym"]
    else:
        model_names = ["ridge", "mlp", "lightgbm", "catboost", "xgboost", "seqnet_asym"]

    if ckpt.exists():
        z = np.load(ckpt)
        print(f"  [{tag}] Loaded cached checkpoint {ckpt.name}!", flush=True)
        oof = {m: z[f"oof_{m}"] for m in model_names}
        te = {m: z[f"te_{m}"] for m in model_names}
    else:
        t0 = time.time()
        print(f"\n[{tag}] Starting 5-fold engine-disjoint CV (n_regimes={n_reg}, N_tr_eng={len(np.unique(d['tr_units']))}, N_te_eng={len(y_te_true)})...", flush=True)
        oof = {m: np.zeros(len(eval_idx), dtype=np.float32) for m in model_names}
        te = {m: np.zeros(len(y_te_true), dtype=np.float32) for m in model_names}

        for f in range(5):
            ft0 = time.time()
            tr_mask = folds != f
            va_eval_mask = eval_folds == f
            va_rows = eval_idx[va_eval_mask]

            # Fit RegimeNormalizer STRICTLY on training fold rows!
            norm = RegimeNormalizer(n_regimes=n_reg, use_regime_norm=use_regime_norm, seed=42 + f)
            norm.fit(d["tr_ops"][tr_mask], d["tr_sens"][tr_mask], d["tr_rul_cap"][tr_mask], d["tr_cycles"][tr_mask])

            # Extract strictly causal tabular features + L=40 sequences for train rows, val eval rows, and test last rows
            tr_rows = np.where(tr_mask)[0]
            F_tr, S_tr = extract_causal_features_and_windows(d["tr_units"], d["tr_cycles"], d["tr_ops"], d["tr_sens"], norm, target_rows=tr_rows, seq_len=SEQ_LEN)
            F_va, S_va = extract_causal_features_and_windows(d["tr_units"], d["tr_cycles"], d["tr_ops"], d["tr_sens"], norm, target_rows=va_rows, seq_len=SEQ_LEN)
            F_te, S_te = extract_causal_features_and_windows(d["te_units"], d["te_cycles"], d["te_ops"], d["te_sens"], norm, target_rows=te_last_idx, seq_len=SEQ_LEN)

            y_tr = d["tr_rul_cap"][tr_rows]
            y_va = d["tr_rul_cap"][va_rows]

            # Engine-balanced sample weights (prevents very long-lived engines from dominating loss)
            u_tr = d["tr_units"][tr_rows]
            _, inv, cnts = np.unique(u_tr, return_inverse=True, return_counts=True)
            w_tr = (cnts.mean() / cnts[inv]).astype(np.float32)

            # StandardScaler fit strictly on F_tr for Ridge & MLP
            sc = StandardScaler()
            F_tr_s = np.clip(sc.fit_transform(F_tr), -8.0, 8.0).astype(np.float32)
            F_va_s = np.clip(sc.transform(F_va), -8.0, 8.0).astype(np.float32)
            F_te_s = np.clip(sc.transform(F_te), -8.0, 8.0).astype(np.float32)

            # 1. Ridge
            rg = Ridge(alpha=500.0)
            rg.fit(F_tr_s, y_tr, sample_weight=w_tr)
            oof["ridge"][va_eval_mask] = np.clip(rg.predict(F_va_s), 0.0, 145.0)
            te["ridge"] += np.clip(rg.predict(F_te_s), 0.0, 145.0).astype(np.float32) / 5.0

            # 2. Tabular MLP (only on primary run)
            if "mlp" in model_names:
                pva_m, pte_m = train_torch_mlp(F_tr_s, y_tr, w_tr, F_va_s, y_va, F_te_s, device, seed=42 + f)
                oof["mlp"][va_eval_mask] = np.clip(pva_m, 0.0, 145.0)
                te["mlp"] += np.clip(pte_m, 0.0, 145.0) / 5.0

            # 3. LightGBM (n_jobs=1 strictly avoids PyTorch-vs-LightGBM Windows OpenMP deadlock!)
            dtr_l = lgb.Dataset(F_tr, label=y_tr, weight=w_tr, free_raw_data=False)
            dva_l = lgb.Dataset(F_va, label=y_va, reference=dtr_l, free_raw_data=False)
            bst_l = lgb.train(
                {
                    "objective": "regression", "metric": "rmse", "learning_rate": 0.06,
                    "num_leaves": 31, "max_bin": 63, "min_child_samples": 40, "subsample": 0.80,
                    "subsample_freq": 1, "colsample_bytree": 0.65, "reg_alpha": 3.0,
                    "reg_lambda": 12.0, "n_jobs": 1, "force_col_wise": True,
                    "seed": 42 + f, "verbose": -1,
                },
                dtr_l, num_boost_round=450, valid_sets=[dva_l],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            bi_l = int(bst_l.best_iteration)
            oof["lightgbm"][va_eval_mask] = np.clip(bst_l.predict(F_va, num_iteration=bi_l, num_threads=1), 0.0, 145.0)
            te["lightgbm"] += np.clip(bst_l.predict(F_te, num_iteration=bi_l, num_threads=1), 0.0, 145.0).astype(np.float32) / 5.0

            # 4. CatBoost
            cb = CatBoostRegressor(
                iterations=550, learning_rate=0.07, depth=6, l2_leaf_reg=8.0,
                loss_function="RMSE", eval_metric="RMSE", random_seed=142 + f,
                thread_count=4, verbose=False,
            )
            cb.fit(F_tr, y_tr, sample_weight=w_tr, eval_set=(F_va, y_va), early_stopping_rounds=30, verbose=False)
            oof["catboost"][va_eval_mask] = np.clip(cb.predict(F_va), 0.0, 145.0)
            te["catboost"] += np.clip(cb.predict(F_te), 0.0, 145.0).astype(np.float32) / 5.0

            # 5. XGBoost-Hist
            xm_tr = xgb.DMatrix(F_tr, label=y_tr, weight=w_tr)
            xm_va = xgb.DMatrix(F_va, label=y_va)
            xm_te = xgb.DMatrix(F_te)
            xb = xgb.train(
                {
                    "objective": "reg:squarederror", "eval_metric": "rmse",
                    "tree_method": "hist", "device": "cpu", "learning_rate": 0.055,
                    "max_depth": 5, "max_bin": 64, "min_child_weight": 25.0, "subsample": 0.80,
                    "colsample_bytree": 0.65, "reg_alpha": 3.0, "reg_lambda": 12.0,
                    "nthread": 4, "seed": 242 + f,
                },
                xm_tr, num_boost_round=450, evals=[(xm_va, "va")],
                early_stopping_rounds=25, verbose_eval=False,
            )
            xbi = int(xb.best_iteration) + 1
            oof["xgboost"][va_eval_mask] = np.clip(xb.predict(xm_va, iteration_range=(0, xbi)), 0.0, 145.0)
            te["xgboost"] += np.clip(xb.predict(xm_te, iteration_range=(0, xbi)), 0.0, 145.0).astype(np.float32) / 5.0

            # 6. Canonical 1D-CNN/LSTM (MSE sequence baseline)
            if "cnn_lstm" in model_names:
                pva_c, pte_c = train_torch_seq(
                    CanonicalCNNLSTM, S_tr, y_tr, w_tr, S_va, y_va, S_te, device,
                    use_asym=False, seed=42 + f, epochs=15, batch_size=256, lr=1.6e-3,
                )
                oof["cnn_lstm"][va_eval_mask] = pva_c
                te["cnn_lstm"] += pte_c / 5.0

            # 7. BW-RUL-SeqNet (MSE-only ablation backbone)
            if "seqnet_mse" in model_names:
                pva_sm, pte_sm = train_torch_seq(
                    BWRULSeqNet, S_tr, y_tr, w_tr, S_va, y_va, S_te, device,
                    use_asym=False, seed=100 + f, epochs=16, batch_size=256, lr=1.8e-3,
                )
                oof["seqnet_mse"][va_eval_mask] = pva_sm
                te["seqnet_mse"] += pte_sm / 5.0

            # 8. BW-RUL-SeqNet (Asymmetric NASA PHM08 Prognostic Loss, 5-fold ensemble!)
            pva_s, pte_s = train_torch_seq(
                BWRULSeqNet, S_tr, y_tr, w_tr, S_va, y_va, S_te, device,
                use_asym=True, seed=42 + f, epochs=16, batch_size=256, lr=1.8e-3,
            )
            oof["seqnet_asym"][va_eval_mask] = pva_s
            te["seqnet_asym"] += pte_s / 5.0

            print(
                f"  [{tag} F{f}] ({time.time()-ft0:5.1f}s) Val RMSE: LGB={rmse_metric(y_va, oof['lightgbm'][va_eval_mask]):.2f} "
                f"CB={rmse_metric(y_va, oof['catboost'][va_eval_mask]):.2f} SeqAsym={rmse_metric(y_va, oof['seqnet_asym'][va_eval_mask]):.2f}",
                flush=True,
            )
            del F_tr, S_tr, F_va, S_va, F_te, S_te, F_tr_s, F_va_s, F_te_s, dtr_l, dva_l, bst_l, cb, xm_tr, xm_va, xm_te, xb
            gc.collect()

        save_d = {"y_eval_cap": y_eval_cap, "y_eval_raw": y_eval_raw, "y_te_true": y_te_true}
        for m in model_names:
            save_d[f"oof_{m}"] = oof[m]
            save_d[f"te_{m}"] = te[m]
        np.savez_compressed(ckpt, **save_d)
        print(f"==> [{tag} 5-FOLD DONE in {time.time()-t0:.1f}s] Saved {ckpt.name}", flush=True)

    # Fit strictly OOF stacks (NEVER touching locked test y_te_true!)
    # 6-family Champion BW-RUL-PRISM: [seqnet_asym, mlp, lightgbm, catboost, xgboost, ridge]
    prism_fams = ["seqnet_asym", "mlp", "lightgbm", "catboost", "xgboost", "ridge"]
    M_oof_p = np.column_stack([oof[m] for m in prism_fams])
    M_te_p = np.column_stack([te[m] for m in prism_fams])
    oof_prism, te_prism, w_prism, b_prism = fit_stack_and_shift(M_oof_p, y_eval_cap, M_te_p, optimize_asym=True)
    oof["bw_rul_prism"] = oof_prism
    te["bw_rul_prism"] = te_prism

    res = {
        "y_eval_cap": y_eval_cap,
        "y_eval_raw": y_eval_raw,
        "y_te_true": y_te_true,
        "oof": oof,
        "te": te,
        "prism_weights": {k: round(float(v), 5) for k, v in zip(prism_fams, w_prism)},
        "prism_oof_asym_shift": round(float(b_prism), 4),
    }

    # Also build Abl_MSEOnly on standard run using [seqnet_mse, mlp, lightgbm, catboost, xgboost, ridge] with symmetric MSE stack
    if use_regime_norm:
        mse_fams = ["seqnet_mse", "mlp", "lightgbm", "catboost", "xgboost", "ridge"]
        M_oof_m = np.column_stack([oof[m] for m in mse_fams])
        M_te_m = np.column_stack([te[m] for m in mse_fams])
        oof_mse, te_mse, w_mse, _ = fit_stack_and_shift(M_oof_m, y_eval_cap, M_te_m, optimize_asym=False)
        oof["abl_mse_only"] = oof_mse
        te["abl_mse_only"] = te_mse
        res["mse_only_weights"] = {k: round(float(v), 5) for k, v in zip(mse_fams, w_mse)}

    for mk in (["ridge", "mlp", "cnn_lstm", "lightgbm", "catboost", "xgboost", "seqnet_asym", "abl_mse_only", "bw_rul_prism"] if use_regime_norm else ["bw_rul_prism"]):
        r_te = rmse_metric(y_te_true, te[mk])
        s_te = nasa_phm08_score(y_te_true, te[mk])
        print(f"    [{tag:14s}] {mk:14s} | Locked Test RMSE={r_te:6.2f} | NASA S-Score={s_te:8.1f}", flush=True)

    return res


def main():
    t0 = time.time()
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] BW-RUL-PRISM Official NASA C-MAPSS Suite | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)
    man = write_manifest()

    std_res = {}
    for sub in SUBSETS:
        std_res[sub] = run_one_subset(sub, device, use_regime_norm=True)

    # Controlled Ablation: No Operating-Regime Normalization on the 2 multi-regime subsets (FD002, FD004)
    noreg_res = {}
    for sub in ("FD002", "FD004"):
        noreg_res[sub] = run_one_subset(sub, device, use_regime_norm=False)

    # Assemble clean summary & replay NPZ
    eval_models = [
        ("ridge", "Ridge-Kinematics"),
        ("mlp", "Tabular-MLP"),
        ("cnn_lstm", "1D-CNN/LSTM (MSE)"),
        ("lightgbm", "LightGBM-Kinematics"),
        ("xgboost", "XGBoost-Kinematics"),
        ("catboost", "CatBoost-Kinematics"),
        ("seqnet_asym", "BW-RUL-SeqNet (Asym)"),
        ("abl_mse_only", "Ablation (MSE-Only)"),
        ("bw_rul_prism", "BW-RUL-PRISM"),
    ]

    summary = {
        "system": "BW-RUL-PRISM",
        "dataset": "Official NASA Ames C-MAPSS Turbofan Jet-Engine Degradation Suite (FD001-FD004, 709 Train / 707 Locked Test Engines)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "protocol": {
            "r_early_train_cap": R_EARLY,
            "test_truth": "RAW UNCAPPED official RUL_FD00*.txt",
            "cv_protocol": "5-fold strict engine-ID-disjoint GroupKFold",
            "seq_len": SEQ_LEN,
            "counts": man["counts"],
        },
        "stack_weights": {sub: std_res[sub]["prism_weights"] for sub in SUBSETS},
        "oof_asym_shifts": {sub: std_res[sub]["prism_oof_asym_shift"] for sub in SUBSETS},
        "models": {},
        "ablation_no_regime_norm": {},
        "conformal_safety_90": {},
        "paired_wilcoxon_vs_prism": {},
    }

    replay = {}
    y_pool = np.concatenate([std_res[sub]["y_te_true"] for sub in SUBSETS])
    replay["y_te_pooled"] = y_pool
    for sub in SUBSETS:
        replay[f"y_te_{sub}"] = std_res[sub]["y_te_true"]
        replay[f"y_oof_{sub}"] = std_res[sub]["y_eval_cap"]

    print("\n================ OFFICIAL NASA C-MAPSS LOCKED 707-ENGINE SCOREBOARD ================", flush=True)
    y_pool_cap = np.minimum(y_pool, R_EARLY)
    for mkey, disp in eval_models:
        summary["models"][mkey] = {"display": disp, "subsets": {}}
        rmses, scores, rmses_c, scores_c = [], [], [], []
        p_pool = []
        for sub in SUBSETS:
            yt = std_res[sub]["y_te_true"]
            yt_c = np.minimum(yt, R_EARLY)
            yp = std_res[sub]["te"][mkey]
            yo = std_res[sub]["oof"][mkey]
            r = rmse_metric(yt, yp)
            sc = nasa_phm08_score(yt, yp)
            rc = rmse_metric(yt_c, yp)
            scc = nasa_phm08_score(yt_c, yp)
            r_oof = rmse_metric(std_res[sub]["y_eval_cap"], yo)
            summary["models"][mkey]["subsets"][sub] = {
                "rmse": round(r, 4),
                "nasa_score": round(sc, 2),
                "mean_score_per_engine": round(sc / len(yt), 4),
                "rmse_cap125": round(rc, 4),
                "nasa_score_cap125": round(scc, 2),
                "oof_rmse": round(r_oof, 4),
            }
            rmses.append(r)
            scores.append(sc)
            rmses_c.append(rc)
            scores_c.append(scc)
            p_pool.append(yp)
            replay[f"{mkey}_{sub}_te"] = yp.astype(np.float32)
            replay[f"{mkey}_{sub}_oof"] = yo.astype(np.float32)
        p_pool_arr = np.concatenate(p_pool)
        replay[f"{mkey}_pooled_te"] = p_pool_arr.astype(np.float32)
        summary["models"][mkey]["aggregate"] = {
            "mean_4subset_rmse": round(float(np.mean(rmses)), 4),
            "pooled_707_rmse": round(rmse_metric(y_pool, p_pool_arr), 4),
            "total_707_nasa_score": round(float(np.sum(scores)), 2),
            "mean_score_per_engine": round(float(np.sum(scores)) / len(y_pool), 4),
            "mean_4subset_rmse_cap125": round(float(np.mean(rmses_c)), 4),
            "pooled_707_rmse_cap125": round(rmse_metric(y_pool_cap, p_pool_arr), 4),
            "total_707_nasa_score_cap125": round(float(np.sum(scores_c)), 2),
        }
        ag = summary["models"][mkey]["aggregate"]
        print(
            f"  {disp:22s} | RAW: M4={ag['mean_4subset_rmse']:5.2f} P707={ag['pooled_707_rmse']:5.2f} S={ag['total_707_nasa_score']:8.1f} | "
            f"CAP125: M4={ag['mean_4subset_rmse_cap125']:5.2f} P707={ag['pooled_707_rmse_cap125']:5.2f} S={ag['total_707_nasa_score_cap125']:6.1f}",
            flush=True,
        )

    # Record Abl_NoRegimeNorm on FD002 & FD004 + Paired Wilcoxon vs Full BW-RUL-PRISM (BOTH Raw & Cap125!)
    p_nr_pool, p_pr_multi, y_multi = [], [], []
    for sub in ("FD002", "FD004"):
        yt = std_res[sub]["y_te_true"]
        yt_c = np.minimum(yt, R_EARLY)
        yp_nr = noreg_res[sub]["te"]["bw_rul_prism"]
        yp_pr = std_res[sub]["te"]["bw_rul_prism"]
        replay[f"abl_noreg_{sub}_te"] = yp_nr.astype(np.float32)
        summary["ablation_no_regime_norm"][sub] = {
            "no_regime_rmse": round(rmse_metric(yt, yp_nr), 4),
            "no_regime_score": round(nasa_phm08_score(yt, yp_nr), 2),
            "prism_rmse": round(rmse_metric(yt, yp_pr), 4),
            "prism_score": round(nasa_phm08_score(yt, yp_pr), 2),
            "no_regime_rmse_cap125": round(rmse_metric(yt_c, yp_nr), 4),
            "no_regime_score_cap125": round(nasa_phm08_score(yt_c, yp_nr), 2),
            "prism_rmse_cap125": round(rmse_metric(yt_c, yp_pr), 4),
            "prism_score_cap125": round(nasa_phm08_score(yt_c, yp_pr), 2),
            "wilcoxon": paired_engine_wilcoxon(yt, yp_pr, yp_nr),
            "wilcoxon_cap125": paired_engine_wilcoxon(yt_c, yp_pr, yp_nr),
        }
        p_nr_pool.append(yp_nr)
        p_pr_multi.append(yp_pr)
        y_multi.append(yt)
    y_m = np.concatenate(y_multi)
    y_mc = np.minimum(y_m, R_EARLY)
    p_nr_m = np.concatenate(p_nr_pool)
    p_pr_m = np.concatenate(p_pr_multi)
    summary["ablation_no_regime_norm"]["pooled_multi_regime_507"] = {
        "no_regime_rmse": round(rmse_metric(y_m, p_nr_m), 4),
        "no_regime_score": round(nasa_phm08_score(y_m, p_nr_m), 2),
        "prism_rmse": round(rmse_metric(y_m, p_pr_m), 4),
        "prism_score": round(nasa_phm08_score(y_m, p_pr_m), 2),
        "no_regime_rmse_cap125": round(rmse_metric(y_mc, p_nr_m), 4),
        "no_regime_score_cap125": round(nasa_phm08_score(y_mc, p_nr_m), 2),
        "prism_rmse_cap125": round(rmse_metric(y_mc, p_pr_m), 4),
        "prism_score_cap125": round(nasa_phm08_score(y_mc, p_pr_m), 2),
        "wilcoxon": paired_engine_wilcoxon(y_m, p_pr_m, p_nr_m),
        "wilcoxon_cap125": paired_engine_wilcoxon(y_mc, p_pr_m, p_nr_m),
    }

    # Split-Conformal One-Sided 90% Pre-Failure Safety Margin (alpha = 0.10, OOF -> Locked Test)
    for mkey in ("bw_rul_prism", "cnn_lstm"):
        summary["conformal_safety_90"][mkey] = {}
        safe_tot = 0
        cush_all = []
        for sub in SUBSETS:
            cf = one_sided_conformal_eval(
                std_res[sub]["y_eval_cap"], std_res[sub]["oof"][mkey],
                std_res[sub]["y_te_true"], std_res[sub]["te"][mkey], alpha=0.10,
            )
            summary["conformal_safety_90"][mkey][sub] = cf
            safe_tot += cf["n_safe_engines"]
            cush_all.append(cf["mean_lead_cushion_cycles"] * cf["n_total_engines"])
        summary["conformal_safety_90"][mkey]["pooled_707"] = {
            "empirical_safety_coverage": round(safe_tot / len(y_pool), 6),
            "late_miss_rate": round(1.0 - safe_tot / len(y_pool), 6),
            "n_safe_engines": int(safe_tot),
            "n_total_engines": int(len(y_pool)),
            "mean_lead_cushion_cycles": round(float(np.sum(cush_all)) / len(y_pool), 4),
        }

    # Engine-level paired Wilcoxon across all 707 locked test engines vs every baseline (Raw + Cap125)
    p_prism_pool = replay["bw_rul_prism_pooled_te"]
    for mkey, _ in eval_models:
        if mkey == "bw_rul_prism":
            continue
        summary["paired_wilcoxon_vs_prism"][mkey] = {
            "pooled_707": paired_engine_wilcoxon(y_pool, p_prism_pool, replay[f"{mkey}_pooled_te"]),
            "pooled_707_cap125": paired_engine_wilcoxon(y_pool_cap, p_prism_pool, replay[f"{mkey}_pooled_te"]),
            "subsets": {
                sub: paired_engine_wilcoxon(std_res[sub]["y_te_true"], std_res[sub]["te"]["bw_rul_prism"], std_res[sub]["te"][mkey])
                for sub in SUBSETS
            },
        }

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (RESULTS_DIR / "cmapss_prism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS_DIR / "cmapss_oof_test_replay.npz", **replay)
    print(f"\n[ALL DONE] Saved cmapss_prism_summary.json & cmapss_oof_test_replay.npz in {summary['elapsed_min']} min!", flush=True)


if __name__ == "__main__":
    main()
