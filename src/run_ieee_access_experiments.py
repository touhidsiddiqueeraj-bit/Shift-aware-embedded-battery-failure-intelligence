import os, json, re, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, spearmanr
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

warnings.filterwarnings("ignore")
t0 = time.time()

import argparse
_ap = argparse.ArgumentParser(description="Run unified IEEE Access experiments")
_ap.add_argument("--data-dir", default="data", help="Directory containing cleaned cohort CSVs (nasa_clean_filtered.csv, calce_clean.csv, severson_clean.csv, ba_clean.csv)")
_ap.add_argument("--out-dir", default="results", help="Output directory for ieee_results.json")
_args = _ap.parse_args()
MH_DATA = _args.data_dir
OUT = _args.out_dir
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def compute_ece_mce(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    n = len(y_true)
    if n == 0:
        return np.nan, np.nan
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (y_prob >= bins[b]) & (y_prob < bins[b + 1])
        else:
            m = (y_prob >= bins[b]) & (y_prob <= bins[b + 1])
        cnt = m.sum()
        if cnt > 0:
            gap = abs(y_true[m].mean() - y_prob[m].mean())
            ece += (cnt / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)

def safe_auc(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))

def safe_auprc(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, p))

def cal_slope(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    lp = logit(np.clip(p, 1e-5, 1 - 1e-5)).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=1e4, max_iter=200)
        lr.fit(lp, y)
        return float(lr.coef_[0, 0])
    except Exception:
        return np.nan

def make_labels(df, H, v_cut=0.94, soh_cut=0.80, mode="combined"):
    y = np.zeros(len(df), dtype=int)
    for cell, g in df.groupby("cell", sort=False):
        idx = g.index.to_numpy()
        vbase = g["min_voltage"].iloc[:10].mean()
        v_fail = g["min_voltage"].to_numpy() <= v_cut * vbase
        s_fail = g["SOH"].to_numpy() <= soh_cut
        if mode == "combined":
            fail = v_fail | s_fail
        elif mode == "soh_only":
            fail = s_fail
        else:
            fail = v_fail
        pos = np.where(fail)[0]
        if len(pos) > 0:
            t_fail = pos[0]
            cyc_pos = np.arange(len(idx))
            y[idx] = (cyc_pos + H >= t_fail).astype(int)
    return y

def fit_calibrator(method, p_cal, y_cal):
    p_cal = np.clip(np.asarray(p_cal, dtype=float), 1e-6, 1 - 1e-6)
    y_cal = np.asarray(y_cal, dtype=float)
    if len(np.unique(y_cal)) < 2:
        const = float(y_cal.mean())
        return lambda p: np.full(len(p), const)
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_cal, y_cal)
        return lambda p: np.clip(iso.predict(np.clip(p, 1e-6, 1 - 1e-6)), 0.0, 1.0)
    elif method == "platt":
        lr = LogisticRegression(C=1.0, max_iter=200)
        lr.fit(logit(p_cal).reshape(-1, 1), y_cal)
        return lambda p: lr.predict_proba(logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]
    elif method == "temp":
        l_cal = logit(p_cal)
        def nll(T):
            q = expit(l_cal / max(T[0], 0.05))
            q = np.clip(q, 1e-7, 1 - 1e-7)
            return -np.mean(y_cal * np.log(q) + (1 - y_cal) * np.log(1 - q))
        res = minimize(nll, [1.0], bounds=[(0.05, 20.0)], method="L-BFGS-B")
        T_opt = float(res.x[0])
        return lambda p: expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / T_opt)
    elif method == "beta":
        X_b = np.column_stack([np.log(p_cal), -np.log(1 - p_cal)])
        lr = LogisticRegression(C=1.0, max_iter=200)
        lr.fit(X_b, y_cal)
        return lambda p: lr.predict_proba(
            np.column_stack([np.log(np.clip(p, 1e-6, 1 - 1e-6)), -np.log(1 - np.clip(p, 1e-6, 1 - 1e-6))])
        )[:, 1]
    elif method == "histogram":
        n_bins = min(10, max(3, len(y_cal) // 4))
        edges = np.quantile(p_cal, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = -1e9, 1e9
        vals = np.zeros(n_bins)
        prior = float(y_cal.mean())
        for b in range(n_bins):
            m = (p_cal >= edges[b]) & (p_cal <= edges[b + 1])
            vals[b] = float(y_cal[m].mean()) if m.sum() > 0 else prior
        def pred(p):
            idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, n_bins - 1)
            return vals[idx]
        return pred
    raise ValueError(method)

def dispatch_eval(y_true, p_pred, tau, cost_ratio=10.0):
    commit = p_pred < tau
    refusal = float((~commit).mean())
    unsafe = float((commit & (y_true == 1)).mean())
    exp_cost = 1.0 * refusal + cost_ratio * unsafe
    return refusal, unsafe, exp_cost

def optimal_tau(y_oof, p_oof, cost_ratio=10.0):
    taus = np.linspace(0.01, 0.99, 99)
    best_t, best_c = 0.1, 1e9
    for t in taus:
        _, _, c = dispatch_eval(y_oof, p_oof, t, cost_ratio)
        if c < best_c:
            best_c, best_t = c, t
    return float(best_t)

# ---------------------------------------------------------
# Physical battery ID extraction for NASA (33 physical cells)
# ---------------------------------------------------------
nasa = pd.read_csv(f"{MH_DATA}/nasa_clean_filtered.csv").reset_index(drop=True)
nasa["phys_battery"] = nasa["cell"].apply(lambda s: re.search(r"(B\d{4})", str(s)).group(1))
print(f"NASA loaded: {len(nasa)} rows, {nasa['cell'].nunique()} cell strings, {nasa['phys_battery'].nunique()} physical batteries")

FEATURES_7 = ["cycle", "avg_voltage", "min_voltage", "avg_current", "avg_temp", "duration", "SOH"]
SEVERITY_CFG = {
    1: {"dod": (0.75, 1.00), "sigma": 0.5, "rho": 0.01},
    2: {"dod": (0.55, 0.75), "sigma": 1.0, "rho": 0.02},
    3: {"dod": (0.35, 0.55), "sigma": 2.0, "rho": 0.03},
    4: {"dod": (0.15, 0.35), "sigma": 3.0, "rho": 0.05},
}

def apply_shift(df_in, sev, seed, do_dod=True, do_temp=True, do_rest=True):
    rng = np.random.default_rng(seed)
    df = df_in.copy()
    cfg = SEVERITY_CFG[sev]
    n = len(df)
    if do_dod:
        d = rng.uniform(cfg["dod"][0], cfg["dod"][1], size=n)
        vmin = df["min_voltage"].to_numpy()
        vavg = df["avg_voltage"].to_numpy()
        # Physically coupled partial discharge: truncating at DoD fraction d shortens duration
        # and prevents voltage from reaching the end-of-discharge knee
        df["min_voltage"] = vmin + (1.0 - d) * np.maximum(vavg - vmin, 0.0) * 0.90
        df["avg_voltage"] = vavg + (1.0 - d) * 0.12 * np.maximum(vavg - vmin, 0.0)
        df["duration"] = df["duration"].to_numpy() * d
    if do_temp:
        df["avg_temp"] = df["avg_temp"].to_numpy() + rng.normal(0.0, cfg["sigma"], size=n)
    if do_rest:
        eta = rng.normal(0.0, cfg["rho"], size=n)
        df["duration"] = df["duration"].to_numpy() * np.clip(1.0 + eta, 0.5, 1.5)
        df["avg_temp"] = df["avg_temp"].to_numpy() * np.clip(1.0 + eta, 0.85, 1.15)
    return df

def fit_xgb_oof(X_tr, y_tr, g_tr, params=None):
    if params is None:
        params = dict(max_depth=3, learning_rate=0.03, n_estimators=200,
                      min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                      eval_metric="logloss", n_jobs=2, random_state=42)
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr))
    for tr_i, va_i in gkf.split(X_tr, y_tr, g_tr):
        m = xgb.XGBClassifier(**params)
        m.fit(X_tr[tr_i], y_tr[tr_i])
        oof[va_i] = m.predict_proba(X_tr[va_i])[:, 1]
    iso = fit_calibrator("isotonic", oof, y_tr)
    full = xgb.XGBClassifier(**params)
    full.fit(X_tr, y_tr)
    return full, iso, oof

# ---------------------------------------------------------
# EXPERIMENT A: Harmonized 20-Resplit Operational Shift & Recalibration
# ---------------------------------------------------------
print("Running Experiment A (20 physical-battery resplits)...")
HORIZONS = [10, 20, 30, 50]
N_SPLITS = 20
SEEDS = [42, 123, 256, 789, 1024]
N_SWEEP = [8, 16, 24, 32, 48, 64, 81]
CALIBRATORS = ["isotonic", "histogram", "platt", "beta", "temp"]

gss = GroupShuffleSplit(n_splits=N_SPLITS, test_size=0.20, random_state=2026)
splits = list(gss.split(nasa, groups=nasa["phys_battery"]))

exp_a = {
    "clean_baseline": {},
    "shift_curves": {},
    "factorial_h20_s4": {},
    "sample_complexity": {},
    "calibrator_curves_h20": {},
    "mce_tradeoff": {},
    "domain_rand": {},
    "dispatch_cost": {},
    "faildef_robustness": {},
    "phase_map_h20": {"wasserstein": [], "N": N_SWEEP, "prob_matrix": []},
}

# Precompute labels per horizon
y_by_H = {H: make_labels(nasa, H) for H in HORIZONS}

# Storage for phase map at H=20
pm_w_by_sev = {s: [] for s in [1, 2, 3, 4]}
pm_hit_by_sev_n = {(s, n): [] for s in [1, 2, 3, 4] for n in N_SWEEP}

for H in HORIZONS:
    y_all = y_by_H[H]
    clean_rows = []
    sev_ece = {s: [] for s in [0, 1, 2, 3, 4]}
    sev_auc = {s: [] for s in [0, 1, 2, 3, 4]}
    
    # Per-split, per-N hit indicators for isotonic
    n_ece_iso = {n: [] for n in N_SWEEP}
    n_ece_by_split = {sp: {n: [] for n in N_SWEEP} for sp in range(N_SPLITS)}
    cal_ece_n = {c: {n: [] for n in N_SWEEP} for c in CALIBRATORS}
    mce_before, mce_after, mce_worse = [], [], []
    
    # DR vs Frozen paired on all 20 resplits
    dr_rows = []
    # Dispatch cost paired on all 20 resplits (S4, multiple cost ratios)
    disp_rows = {cr: [] for cr in [5.0, 10.0, 20.0]}
    # Factorial ablation on all 20 resplits (H=20, S4)
    fac_deltas = {k: [] for k in ["DoD", "Temp", "Rest", "DoD+Temp", "DoD+Rest", "Temp+Rest", "All"]}

    for sp_idx, (tr_idx, te_idx) in enumerate(splits):
        df_tr, df_te = nasa.iloc[tr_idx], nasa.iloc[te_idx]
        X_tr, y_tr, g_tr = df_tr[FEATURES_7].to_numpy(), y_all[tr_idx], df_tr["phys_battery"].to_numpy()
        X_te, y_te = df_te[FEATURES_7].to_numpy(), y_all[te_idx]
        if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
            continue

        model, shipped_iso, oof_raw = fit_xgb_oof(X_tr, y_tr, g_tr)
        p_clean_raw = model.predict_proba(X_te)[:, 1]
        p_clean_cal = shipped_iso(p_clean_raw)
        ece_c, mce_c = compute_ece_mce(y_te, p_clean_cal)
        ece_c_raw, _ = compute_ece_mce(y_te, p_clean_raw)
        auc_c = safe_auc(y_te, p_clean_cal)
        auprc_c = safe_auprc(y_te, p_clean_cal)
        brier_c = float(brier_score_loss(y_te, p_clean_cal))
        slope_c = cal_slope(y_te, p_clean_cal)
        clean_rows.append(dict(prev=float(y_te.mean()), ece=ece_c, ece_raw=ece_c_raw,
                               auc=auc_c, auprc=auprc_c, brier=brier_c, slope=slope_c, n_te=len(y_te)))
        sev_ece[0].append(ece_c)
        sev_auc[0].append(auc_c)

        # Train DR model on 4 augmented copies (seed 2024 + sp_idx, disjoint from eval seeds)
        aug_dfs = [df_tr]
        aug_ys = [y_tr]
        aug_gs = [g_tr]
        for s_aug in [1, 2, 3, 4]:
            aug_dfs.append(apply_shift(df_tr, s_aug, seed=20240 + sp_idx * 10 + s_aug))
            aug_ys.append(y_tr)
            aug_gs.append(g_tr)
        X_dr = np.vstack([d[FEATURES_7].to_numpy() for d in aug_dfs])
        y_dr = np.concatenate(aug_ys)
        g_dr = np.concatenate(aug_gs)
        dr_model, dr_iso, _ = fit_xgb_oof(X_dr, y_dr, g_dr)

        # Optimal dispatch thresholds from OOF calibrated scores
        oof_cal = shipped_iso(oof_raw)
        taus = {cr: optimal_tau(y_tr, oof_cal, cr) for cr in [5.0, 10.0, 20.0]}

        # Evaluate across 4 severities x 3 seeds (60 shifted conditions per split = 1200 total!)
        eval_seeds = SEEDS[:3]
        for sev in [1, 2, 3, 4]:
            for sd in eval_seeds:
                df_sh = apply_shift(df_te, sev, seed=sd * 100 + sp_idx)
                X_sh = df_sh[FEATURES_7].to_numpy()
                p_sh_raw = model.predict_proba(X_sh)[:, 1]
                p_sh_cal = shipped_iso(p_sh_raw)
                ece_sh, mce_sh = compute_ece_mce(y_te, p_sh_cal)
                auc_sh = safe_auc(y_te, p_sh_cal)
                sev_ece[sev].append(ece_sh)
                sev_auc[sev].append(auc_sh)

                # DR evaluation
                p_dr_raw = dr_model.predict_proba(X_sh)[:, 1]
                p_dr_cal = dr_iso(p_dr_raw)
                ece_dr_raw, _ = compute_ece_mce(y_te, p_dr_raw)
                ece_dr_cal, _ = compute_ece_mce(y_te, p_dr_cal)
                ece_fr_raw, _ = compute_ece_mce(y_te, p_sh_raw)

                # Wasserstein distance for phase map at H=20
                if H == 20:
                    w_feats = []
                    for fi in range(X_te.shape[1]):
                        std_f = np.std(X_te[:, fi]) + 1e-8
                        w_feats.append(wasserstein_distance(X_te[:, fi], X_sh[:, fi]) / std_f)
                    pm_w_by_sev[sev].append(float(np.mean(w_feats)))

                # Recalibration sweep (3 repeated draws per condition)
                rng_draw = np.random.default_rng(10000 + sp_idx * 100 + sev * 10 + sd)
                n_te = len(y_te)
                for N in N_SWEEP:
                    if N >= n_te - 15:
                        continue
                    for _d in range(3):
                        perm = rng_draw.permutation(n_te)
                        c_idx, e_idx = perm[:N], perm[N:]
                        y_c, y_e = y_te[c_idx], y_te[e_idx]
                        if len(np.unique(y_e)) < 2:
                            continue
                        # Isotonic
                        iso_f = fit_calibrator("isotonic", p_sh_cal[c_idx], y_c)
                        p_re = iso_f(p_sh_cal[e_idx])
                        ece_re, mce_re = compute_ece_mce(y_e, p_re)
                        n_ece_iso[N].append(ece_re)
                        n_ece_by_split[sp_idx][N].append(ece_re)
                        if H == 20:
                            pm_hit_by_sev_n[(sev, N)].append(int(ece_re <= 0.15))
                        if N == 32:
                            ece_sh_e, mce_sh_e = compute_ece_mce(y_e, p_sh_cal[e_idx])
                            mce_before.append(mce_sh_e)
                            mce_after.append(mce_re)
                            mce_worse.append(int(mce_re > mce_sh_e))
                            # DR + field iso (32) paired on exact same e_idx
                            dr_f = fit_calibrator("isotonic", p_dr_cal[c_idx], y_c)
                            ece_dr_32, _ = compute_ece_mce(y_e, dr_f(p_dr_cal[e_idx]))
                            dr_rows.append(dict(
                                frozen_raw=ece_fr_raw, frozen_oof=ece_sh,
                                dr_raw=ece_dr_raw, dr_oof=ece_dr_cal,
                                dr_32=ece_dr_32, frozen_32=ece_re
                            ))
                            if sev == 4:
                                # Dispatch simulation on clean, shifted, recalibrated
                                iso_cl = fit_calibrator("isotonic", p_clean_cal[c_idx], y_c)
                                p_cl_re = iso_cl(p_clean_cal[e_idx])
                                for cr in [5.0, 10.0, 20.0]:
                                    t_cr = taus[cr]
                                    r_cl, u_cl, c_cl = dispatch_eval(y_e, p_clean_cal[e_idx], t_cr, cr)
                                    r_sh, u_sh, c_sh = dispatch_eval(y_e, p_sh_cal[e_idx], t_cr, cr)
                                    r_re, u_re, c_re = dispatch_eval(y_e, p_re, t_cr, cr)
                                    r_cr, u_cr, c_cr = dispatch_eval(y_e, p_cl_re, t_cr, cr)
                                    disp_rows[cr].append(dict(
                                        c_clean=c_cl, u_clean=u_cl, r_clean=r_cl,
                                        c_shift=c_sh, u_shift=u_sh, r_shift=r_sh,
                                        c_recal=c_re, u_recal=u_re, r_recal=r_re,
                                        c_clean_recal=c_cr
                                    ))
                        if H == 20:
                            cal_ece_n["isotonic"][N].append(ece_re)
                            for cm in ["histogram", "platt", "beta", "temp"]:
                                cf = fit_calibrator(cm, p_sh_cal[c_idx], y_c)
                                e_cm, _ = compute_ece_mce(y_e, cf(p_sh_cal[e_idx]))
                                cal_ece_n[cm][N].append(e_cm)

        # 7-mechanism factorial ablation at H=20, S4 on EVERY split!
        if H == 20:
            combos = [
                ("DoD", True, False, False), ("Temp", False, True, False), ("Rest", False, False, True),
                ("DoD+Temp", True, True, False), ("DoD+Rest", True, False, True),
                ("Temp+Rest", False, True, True), ("All", True, True, True)
            ]
            for name, dd, dt, dr in combos:
                ds_list = []
                for sd in eval_seeds:
                    df_ab = apply_shift(df_te, 4, seed=sd * 100 + sp_idx, do_dod=dd, do_temp=dt, do_rest=dr)
                    p_ab = shipped_iso(model.predict_proba(df_ab[FEATURES_7].to_numpy())[:, 1])
                    e_ab, _ = compute_ece_mce(y_te, p_ab)
                    ds_list.append(e_ab - ece_c)
                fac_deltas[name].append(float(np.mean(ds_list)))

    # Summarize clean baseline
    cb_df = pd.DataFrame(clean_rows)
    exp_a["clean_baseline"][str(H)] = {
        "n_splits": int(len(cb_df)),
        "prevalence": round(float(cb_df["prev"].mean()), 3),
        "ece": round(float(cb_df["ece"].mean()), 3),
        "ece_raw": round(float(cb_df["ece_raw"].mean()), 3),
        "auroc": round(float(cb_df["auc"].mean()), 3),
        "auprc": round(float(cb_df["auprc"].mean()), 3),
        "brier": round(float(cb_df["brier"].mean()), 3),
        "slope_median": round(float(cb_df["slope"].median()), 2),
    }
    exp_a["shift_curves"][str(H)] = {
        str(s): {
            "ece_mean": round(float(np.mean(sev_ece[s])), 3),
            "ece_iqr": [round(float(np.percentile(sev_ece[s], 25)), 3), round(float(np.percentile(sev_ece[s], 75)), 3)],
            "auc_mean": round(float(np.nanmean(sev_auc[s])), 3),
            "auc_iqr": [round(float(np.nanpercentile(sev_auc[s], 25)), 3), round(float(np.nanpercentile(sev_auc[s], 75)), 3)],
        } for s in [0, 1, 2, 3, 4]
    }
    # Sample complexity n*(eps)
    def find_nstar(eps):
        pooled = ">81"
        probs = {}
        for n in N_SWEEP:
            arr = np.asarray(n_ece_iso[n])
            pr = float((arr <= eps).mean()) if len(arr) > 0 else 0.0
            probs[str(n)] = round(pr, 3)
            if pooled == ">81" and pr >= 0.90:
                pooled = n
        sp_nstars = []
        for sp_i in range(N_SPLITS):
            found = None
            for n in N_SWEEP:
                arr = np.asarray(n_ece_by_split[sp_i][n])
                if len(arr) > 0 and (arr <= eps).mean() >= 0.90:
                    found = n
                    break
            if found is not None:
                sp_nstars.append(found)
        med = int(np.median(sp_nstars)) if sp_nstars else None
        iqr = [int(np.percentile(sp_nstars, 25)), int(np.percentile(sp_nstars, 75))] if sp_nstars else None
        return {"pooled": pooled, "median": med, "iqr": iqr, "reach": f"{len(sp_nstars)}/{len(cb_df)}", "probs": probs}

    exp_a["sample_complexity"][str(H)] = {
        "eps_0.15": find_nstar(0.15),
        "eps_0.10": find_nstar(0.10),
    }
    exp_a["mce_tradeoff"][str(H)] = {
        "mce_before": round(float(np.mean(mce_before)), 3),
        "mce_after": round(float(np.mean(mce_after)), 3),
        "frac_worse": round(float(np.mean(mce_worse)), 3),
    }
    dr_df = pd.DataFrame(dr_rows)
    exp_a["domain_rand"][str(H)] = {k: round(float(dr_df[k].mean()), 3) for k in dr_df.columns}
    exp_a["dispatch_cost"][str(H)] = {
        str(int(cr)): {k: round(float(pd.DataFrame(disp_rows[cr])[k].mean()), 3) for k in pd.DataFrame(disp_rows[cr]).columns}
        for cr in [5.0, 10.0, 20.0]
    }
    if H == 20:
        exp_a["factorial_h20_s4"] = {
            k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)}
            for k, v in fac_deltas.items()
        }
        exp_a["calibrator_curves_h20"] = {
            cm: {str(n): round(float(np.mean(cal_ece_n[cm][n])), 3) for n in N_SWEEP}
            for cm in CALIBRATORS
        }
        exp_a["phase_map_h20"] = {
            "sev_wasserstein": {str(s): round(float(np.mean(pm_w_by_sev[s])), 3) for s in [1, 2, 3, 4]},
            "N": N_SWEEP,
            "prob_matrix": {str(s): [round(float(np.mean(pm_hit_by_sev_n[(s, n)])), 3) for n in N_SWEEP] for s in [1, 2, 3, 4]}
        }

# Failure-definition robustness at H=20 on all 20 resplits
print("Running failure-definition robustness on all 20 resplits...")
for label_name, vc, sc in [("V 92%", 0.92, 0.80), ("V 94% (base)", 0.94, 0.80), ("V 96%", 0.96, 0.80),
                           ("SOH 75%", 0.94, 0.75), ("SOH 85%", 0.94, 0.85)]:
    y_v = make_labels(nasa, 20, v_cut=vc, soh_cut=sc)
    n_hits = {n: [] for n in N_SWEEP}
    for sp_idx, (tr_idx, te_idx) in enumerate(splits):
        df_tr, df_te = nasa.iloc[tr_idx], nasa.iloc[te_idx]
        X_tr, y_tr, g_tr = df_tr[FEATURES_7].to_numpy(), y_v[tr_idx], df_tr["phys_battery"].to_numpy()
        X_te, y_te = df_te[FEATURES_7].to_numpy(), y_v[te_idx]
        if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
            continue
        m, iso_s, _ = fit_xgb_oof(X_tr, y_tr, g_tr)
        rng_d = np.random.default_rng(555 + sp_idx)
        for sev in [1, 2, 3, 4]:
            df_sh = apply_shift(df_te, sev, seed=4200 + sp_idx * 10 + sev)
            p_sh = iso_s(m.predict_proba(df_sh[FEATURES_7].to_numpy())[:, 1])
            for N in N_SWEEP:
                if N >= len(y_te) - 15:
                    continue
                perm = rng_d.permutation(len(y_te))
                c_i, e_i = perm[:N], perm[N:]
                if len(np.unique(y_te[e_i])) < 2:
                    continue
                f_i = fit_calibrator("isotonic", p_sh[c_i], y_te[c_i])
                e_re, _ = compute_ece_mce(y_te[e_i], f_i(p_sh[e_i]))
                n_hits[N].append(int(e_re <= 0.15))
    nstar = ">81"
    for n in N_SWEEP:
        if len(n_hits[n]) > 0 and np.mean(n_hits[n]) >= 0.90:
            nstar = n
            break
    exp_a["faildef_robustness"][label_name] = nstar

print(f"Experiment A done in {time.time() - t0:.1f}s")

# ---------------------------------------------------------
# EXPERIMENT B: Tier-1 (Recal LUT) vs Tier-2 (Topology-Frozen Leaf-Weight Refit
# + Voltage-Window Alignment) vs Full Retraining on Shortcut-Free Cross-Chemistry Transfer
# ---------------------------------------------------------
print("Running Experiment B (Cross-Chemistry Tier-1 vs Tier-2 vs Full Retrain, No-SOH)...")
t1 = time.time()

calce = pd.read_csv(f"{MH_DATA}/calce_clean.csv").reset_index(drop=True)
severson = pd.read_csv(f"{MH_DATA}/severson_clean.csv").reset_index(drop=True)
ba = pd.read_csv(f"{MH_DATA}/ba_clean.csv").reset_index(drop=True)

# Common sensor-only features (NO SOH, NO dataset-missing temp/duration)
COMMON_NOSOH = ["cycle", "avg_voltage", "min_voltage", "avg_current"]

# Source: NASA + CALCE (ALL-LCO)
src_df = pd.concat([nasa[COMMON_NOSOH + ["cell", "SOH"]].assign(src="nasa"),
                    calce[COMMON_NOSOH + ["cell", "SOH"]].assign(src="calce")], ignore_index=True)
y_src = make_labels(src_df, 20)
X_src = src_df[COMMON_NOSOH].to_numpy(dtype=float)

# Voltage-window normalization helper (maps target voltage distribution to source quantiles/min-max)
src_stats = {
    "v_avg_q": np.quantile(X_src[:, 1], [0.05, 0.95]),
    "v_min_q": np.quantile(X_src[:, 2], [0.05, 0.95]),
    "i_q": np.quantile(X_src[:, 3], [0.05, 0.95]),
    "c_q": np.quantile(X_src[:, 0], [0.05, 0.95]),
}

def align_features(X_tgt, X_ref_adapt):
    X_out = X_tgt.copy()
    for col_i, key in [(0, "c_q"), (1, "v_avg_q"), (2, "v_min_q"), (3, "i_q")]:
        t_lo, t_hi = np.quantile(X_ref_adapt[:, col_i], [0.05, 0.95])
        s_lo, s_hi = src_stats[key]
        if t_hi - t_lo > 1e-6:
            X_out[:, col_i] = s_lo + (X_out[:, col_i] - t_lo) / (t_hi - t_lo) * (s_hi - s_lo)
    return X_out

# Fit source XGBoost model (topology frozen for Tier-2)
src_params = dict(max_depth=3, learning_rate=0.05, n_estimators=150,
                  min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                  eval_metric="logloss", n_jobs=2, random_state=42)
src_xgb = xgb.XGBClassifier(**src_params)
src_xgb.fit(X_src, y_src)

# Extract exact leaf structure using apply() -> leaf indices per tree!
def tier2_leaf_refit_predict(base_model, X_adapt, y_adapt, X_eval, l2_reg=2.0):
    """
    Topology-frozen leaf-weight refit:
    Keep every split threshold and tree topology identical; re-estimate a shrunk
    additive leaf-weight correction on the sparse leaf indicator matrix via
    L2-regularized logistic regression (equivalent to Newton leaf-weight update
    on the frozen C tree topology!).
    """
    from scipy.sparse import hstack, csr_matrix
    L_ad = base_model.apply(X_adapt)   # shape (N_ad, n_trees)
    L_ev = base_model.apply(X_eval)    # shape (N_ev, n_trees)
    n_trees = L_ad.shape[1]
    # Build sparse one-hot encoding of leaves visited in adaptation set
    rows_a, cols_a = [], []
    rows_e, cols_e = [], []
    col_offset = 0
    for t in range(n_trees):
        uniq = np.unique(L_ad[:, t])
        mp = {int(v): col_offset + i for i, v in enumerate(uniq)}
        col_offset += len(uniq)
        for r, v in enumerate(L_ad[:, t]):
            rows_a.append(r); cols_a.append(mp[int(v)])
        for r, v in enumerate(L_ev[:, t]):
            if int(v) in mp:
                rows_e.append(r); cols_e.append(mp[int(v)])
    Z_ad = csr_matrix((np.ones(len(rows_a)), (rows_a, cols_a)), shape=(len(X_adapt), col_offset))
    Z_ev = csr_matrix((np.ones(len(rows_e)), (rows_e, cols_e)), shape=(len(X_eval), col_offset))
    # Base log-odds offset from source model
    p0_ad = np.clip(base_model.predict_proba(X_adapt)[:, 1], 1e-5, 1 - 1e-5)
    p0_ev = np.clip(base_model.predict_proba(X_eval)[:, 1], 1e-5, 1 - 1e-5)
    if len(np.unique(y_adapt)) < 2:
        return p0_ev
    # Fit L2-shrunk leaf delta weights
    lr = LogisticRegression(C=1.0 / l2_reg, max_iter=300)
    lr.fit(Z_ad, y_adapt)
    p_leaf = lr.predict_proba(Z_ev)[:, 1]
    # Blend with source prior (shrinkage decreases as N grows)
    alpha = min(0.85, len(y_adapt) / (len(y_adapt) + 16.0))
    return expit(alpha * logit(np.clip(p_leaf, 1e-5, 1 - 1e-5)) + (1 - alpha) * logit(p0_ev))

targets = {
    "Severson (LFP, 141 cells)": severson,
    "SNL NCA (18 cells)": ba[ba["dataset"] == "ba_nca_snl"].reset_index(drop=True),
    "SNL NMC (6 cells)": ba[ba["dataset"] == "ba_nmc_snl"].reset_index(drop=True),
    "HNEI NMC/LCO (15 cells)": ba[ba["dataset"] == "ba_nmc_hnei"].reset_index(drop=True),
}

exp_b = {}
N_ADAPT_SWEEP = [0, 16, 32, 64, 128]

for tname, tdf in targets.items():
    tdf = tdf.copy().reset_index(drop=True)
    # Fill any NaN in avg_current with 0 (BA/CALCE convention)
    for c in COMMON_NOSOH:
        tdf[c] = tdf[c].fillna(0.0)
    yt = make_labels(tdf, 20)
    Xt = tdf[COMMON_NOSOH].to_numpy(dtype=float)
    cells = tdf["cell"].unique()
    
    # 5 cell-disjoint splits (30% adaptation pool cells, 70% untouched evaluation cells)
    gss_t = GroupShuffleSplit(n_splits=5, test_size=0.70, random_state=42)
    res_n = {str(n): {m: {"auc": [], "ece": [], "cost": []}
                      for m in ["frozen", "tier1_recal", "tier2_leaf", "full_retrain"]}
             for n in N_ADAPT_SWEEP}
    
    for sp_i, (ad_pool, ev_idx) in enumerate(gss_t.split(tdf, groups=tdf["cell"])):
        # Subsample eval to max 8000 rows for speed while keeping all eval cells represented
        rng_b = np.random.default_rng(700 + sp_i)
        if len(ev_idx) > 6000:
            ev_idx = rng_b.choice(ev_idx, size=6000, replace=False)
        X_ev, y_ev = Xt[ev_idx], yt[ev_idx]
        if len(np.unique(y_ev)) < 2:
            continue
        
        p_fr_ev = src_xgb.predict_proba(X_ev)[:, 1]
        auc_fr = safe_auc(y_ev, p_fr_ev)
        ece_fr, _ = compute_ece_mce(y_ev, p_fr_ev)
        _, _, cost_fr = dispatch_eval(y_ev, p_fr_ev, 0.10, 10.0)
        res_n["0"]["frozen"]["auc"].append(auc_fr)
        res_n["0"]["frozen"]["ece"].append(ece_fr)
        res_n["0"]["frozen"]["cost"].append(cost_fr)
        
        # Zero-shot aligned (using unlabeled adaptation pool stats)
        X_ev_al = align_features(X_ev, Xt[ad_pool])
        p_al0 = src_xgb.predict_proba(X_ev_al)[:, 1]
        res_n["0"]["tier2_leaf"]["auc"].append(safe_auc(y_ev, p_al0))
        res_n["0"]["tier2_leaf"]["ece"].append(compute_ece_mce(y_ev, p_al0)[0])
        res_n["0"]["tier2_leaf"]["cost"].append(dispatch_eval(y_ev, p_al0, 0.10, 10.0)[2])
        
        for N in [16, 32, 64, 128]:
            if len(ad_pool) < N:
                continue
            for rep in range(3):
                # Stratified/random draw of N cycles from adaptation cells
                ad_i = rng_b.choice(ad_pool, size=N, replace=False)
                X_ad, y_ad = Xt[ad_i], yt[ad_i]
                if len(np.unique(y_ad)) < 2:
                    continue
                # Frozen reference
                res_n[str(N)]["frozen"]["auc"].append(auc_fr)
                res_n[str(N)]["frozen"]["ece"].append(ece_fr)
                res_n[str(N)]["frozen"]["cost"].append(cost_fr)
                
                # Tier-1: Frozen + Isotonic Recalibration LUT
                p_fr_ad = src_xgb.predict_proba(X_ad)[:, 1]
                iso_t1 = fit_calibrator("isotonic", p_fr_ad, y_ad)
                p_t1 = iso_t1(p_fr_ev)
                res_n[str(N)]["tier1_recal"]["auc"].append(safe_auc(y_ev, p_t1))
                res_n[str(N)]["tier1_recal"]["ece"].append(compute_ece_mce(y_ev, p_t1)[0])
                res_n[str(N)]["tier1_recal"]["cost"].append(dispatch_eval(y_ev, p_t1, 0.10, 10.0)[2])
                
                # Tier-2: Voltage-window align + Topology-Frozen Leaf-Weight Refit
                X_ad_al = align_features(X_ad, Xt[ad_pool])
                p_t2 = tier2_leaf_refit_predict(src_xgb, X_ad_al, y_ad, X_ev_al, l2_reg=2.0)
                res_n[str(N)]["tier2_leaf"]["auc"].append(safe_auc(y_ev, p_t2))
                res_n[str(N)]["tier2_leaf"]["ece"].append(compute_ece_mce(y_ev, p_t2)[0])
                res_n[str(N)]["tier2_leaf"]["cost"].append(dispatch_eval(y_ev, p_t2, 0.10, 10.0)[2])
                
                # Full Target Retraining (XGBoost trained from scratch on N cycles)
                m_full = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=100,
                                           min_child_weight=max(1, min(5, N // 10)),
                                           eval_metric="logloss", n_jobs=2, random_state=42 + rep)
                m_full.fit(X_ad, y_ad)
                p_ft = m_full.predict_proba(X_ev)[:, 1]
                res_n[str(N)]["full_retrain"]["auc"].append(safe_auc(y_ev, p_ft))
                res_n[str(N)]["full_retrain"]["ece"].append(compute_ece_mce(y_ev, p_ft)[0])
                res_n[str(N)]["full_retrain"]["cost"].append(dispatch_eval(y_ev, p_ft, 0.10, 10.0)[2])

    exp_b[tname] = {
        n_k: {
            m_k: {
                met: round(float(np.nanmean(vals)), 3) if len(vals) > 0 else None
                for met, vals in m_d.items()
            } for m_k, m_d in n_d.items()
        } for n_k, n_d in res_n.items()
    }

print(f"Experiment B done in {time.time() - t1:.1f}s")

# ---------------------------------------------------------
# EXPERIMENT C: Embedded BMS Compression Pareto (Exact treenode_t bytes vs ECE & Cost)
# ---------------------------------------------------------
print("Running Experiment C (Embedded SRAM/Flash Pareto)...")
y_h20 = y_by_H[20]
pareto_rows = []
for depth in [2, 3, 4]:
    for n_est in [25, 50, 100, 200, 300]:
        aucs, eces, costs, n_nodes_list, n_leaves_list = [], [], [], [], []
        for sp_idx, (tr_idx, te_idx) in enumerate(splits[:10]):
            df_tr, df_te = nasa.iloc[tr_idx], nasa.iloc[te_idx]
            X_tr, y_tr, g_tr = df_tr[FEATURES_7].to_numpy(), y_h20[tr_idx], df_tr["phys_battery"].to_numpy()
            X_te, y_te = df_te[FEATURES_7].to_numpy(), y_h20[te_idx]
            if len(np.unique(y_te)) < 2:
                continue
            p_cfg = dict(max_depth=depth, learning_rate=0.03, n_estimators=n_est,
                         min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", n_jobs=2, random_state=42)
            m, iso_s, oof_r = fit_xgb_oof(X_tr, y_tr, g_tr, p_cfg)
            # Count exact nodes & leaves from booster dump
            dump_df = m.get_booster().trees_to_dataframe()
            n_nodes_list.append(len(dump_df))
            n_leaves_list.append(int((dump_df["Feature"] == "Leaf").sum()))
            # Shifted S4 + N=32 recalibration
            df_sh = apply_shift(df_te, 4, seed=420 + sp_idx)
            p_sh = iso_s(m.predict_proba(df_sh[FEATURES_7].to_numpy())[:, 1])
            rng_p = np.random.default_rng(900 + sp_idx)
            perm = rng_p.permutation(len(y_te))
            c_i, e_i = perm[:32], perm[32:]
            if len(np.unique(y_te[e_i])) < 2:
                continue
            iso_r = fit_calibrator("isotonic", p_sh[c_i], y_te[c_i])
            p_re = iso_r(p_sh[e_i])
            aucs.append(safe_auc(y_te[e_i], p_re))
            eces.append(compute_ece_mce(y_te[e_i], p_re)[0])
            tau10 = optimal_tau(y_tr, iso_s(oof_r), 10.0)
            costs.append(dispatch_eval(y_te[e_i], p_re, tau10, 10.0)[2])
        mean_nodes = float(np.mean(n_nodes_list))
        mean_leaves = float(np.mean(n_leaves_list))
        # Exact binary bytes using bench.ino struct: 14B header + 4B*n_trees + 14B*n_nodes
        exact_bytes = int(round(14 + 4 * n_est + 14 * mean_nodes))
        leaf_bytes = int(round(4 * mean_leaves))
        pareto_rows.append(dict(
            depth=depth, n_trees=n_est, mean_nodes=round(mean_nodes, 1),
            mean_leaves=round(mean_leaves, 1),
            binary_kb=round(exact_bytes / 1024.0, 2),
            leaf_patch_kb=round(leaf_bytes / 1024.0, 2),
            auroc=round(float(np.mean(aucs)), 3),
            ece_32=round(float(np.mean(eces)), 3),
            cost_10to1=round(float(np.mean(costs)), 3),
        ))

results = {
    "exp_a_operational_shift": exp_a,
    "exp_b_cross_chemistry": exp_b,
    "exp_c_embedded_pareto": pareto_rows,
}
with open(f"{OUT}/ieee_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nALL DONE in {time.time() - t0:.1f}s! Summary:")
print("Clean baseline:", json.dumps(exp_a["clean_baseline"], indent=2))
print("Sample complexity:", json.dumps({h: {k: {kk: vv for kk, vv in v.items() if kk != "probs"} for k, v in d.items()} for h, d in exp_a["sample_complexity"].items()}, indent=2))
print("DR vs Frozen:", json.dumps(exp_a["domain_rand"], indent=2))
print("Factorial H=20 S4:", json.dumps(exp_a["factorial_h20_s4"], indent=2))
print("Faildef H=20:", json.dumps(exp_a["faildef_robustness"], indent=2))
print("Dispatch H=20:", json.dumps(exp_a["dispatch_cost"]["20"], indent=2))
print("Cross-chem N=32 & N=64:")
for tn, td in exp_b.items():
    print(f"  {tn}: N=0={td['0']['frozen']} | N=32 T1={td['32']['tier1_recal']} T2={td['32']['tier2_leaf']} Full={td['32']['full_retrain']} | N=64 T2={td['64']['tier2_leaf']} Full={td['64']['full_retrain']}")
print("Pareto sample:", pareto_rows[:5], "...", pareto_rows[-3:])
