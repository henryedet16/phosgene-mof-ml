
"""
Supplementary validation checks for the MOF / COCl2 pipeline
Purpose:
    Addresses concerns on sample size, descriptor/target overlap and
    validation. Reads data/mof_cocl2_dataset.csv and reports:
      * leave-one-out (LOO) versus leave-one-MOF-out (LOMO) cross-validation
      * scaler fitted on all data versus fitted inside each fold
      * mean-predictor and 1-nearest-neighbour baselines
      * bootstrap interval for LOO R^2 and a permutation test (200 shuffles)
      * descriptor redundancy, rank, and target/descriptor correlation checks
      * ablation without thermodynamic and response descriptors
      * identities linking sensitivity, band gap and the frontier descriptors
      * variance of each target explained by framework identity
      * descriptor groups, rank correlations and ranking stability

Usage
    python supplementary_validation_checks.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parent / "data" / "mof_cocl2_dataset.csv"
df = pd.read_csv(DATA)

# Same descriptor set as the main pipeline (variance filter, std > 1e-4).
ALL_FEATURES = [
    "C_Cl_bond", "C_O_gas", "M_M_dist", "C_C_bond", "O_O_dist", "C_O_surf",
    "C_H_bond", "O_H_bond", "Site_binary",
    "IP", "EA", "HOMO", "LUMO", "Eg", "mu_ChemPot", "eta_Hardness", "S_Softness",
    "chi_Electronegativity", "Electrophilicity",
    "delta_HOMO", "delta_Eg", "sigma_ratio", "sigma_log", "Dipole_D",
    "delta_S", "Dipole_change", "Eg_complex_ref_ratio",
    "Metal1_charge", "Metal2_charge", "Avg_metal_charge", "delta_Q",
    "delta_Avg_metal_charge", "NBO_E2_kcalmol", "NBO_ratio",
    "Delta_H_eV", "Delta_G_eV", "Delta_G_H_ratio",
    "HOMO_ref", "Eg_ref", "eta_ref", "Avg_metal_ref", "NBO_E2_ref", "Dipole_ref",
]
FEATURES_USED = [f for f in ALL_FEATURES if df[f].std() > 1e-4]

EADS_FEATURES = [f for f in FEATURES_USED if f not in
                 ["delta_S", "Sensitivity_pct", "Rt_298K", "Rt_400K",
                  "sigma_ratio", "sigma_log", "Dipole_change"]]
SENS_FEATURES = [f for f in FEATURES_USED if f not in ["Rt_298K", "Rt_400K"]]
RT_FEATURES = [f for f in FEATURES_USED if f not in ["Sensitivity_pct"]]
SENS_EXCLUDED = [
    "Rt_298K", "Rt_400K", "delta_S", "delta_Eg", "sigma_ratio", "sigma_log",
    "Eg_complex_ref_ratio", "IP", "EA", "HOMO", "LUMO", "Eg", "mu_ChemPot",
    "eta_Hardness", "S_Softness", "chi_Electronegativity", "Electrophilicity",
]
SENS_STRICT_FEATURES = [f for f in FEATURES_USED if f not in SENS_EXCLUDED]
groups = df["MOF_Type"].values


def cv(X, y, make_model, splitter, grp=None):
    """Cross-validation with the scaler fitted inside every training fold."""
    pred = np.zeros(len(y))
    for tr, te in splitter.split(X, y, grp):
        model = make_pipeline(StandardScaler(), make_model())
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
    return r2_score(y, pred), np.sqrt(mean_squared_error(y, pred)), pred


tasks = {
    "Eads":  (EADS_FEATURES, "Eads_eV", lambda: Lasso(alpha=0.01)),
    "Sens":  (SENS_FEATURES, "Sensitivity_pct", lambda: Ridge(alpha=0.1)),
    "SensStrict": (SENS_STRICT_FEATURES, "Sensitivity_pct", lambda: Ridge(alpha=0.1)),
    "Rt298": (RT_FEATURES, "Rt_298K", lambda: Ridge(alpha=0.5)),
    "Rt400": (RT_FEATURES, "Rt_400K", lambda: Ridge(alpha=0.5)),
}

for name, (feats, target, make_model) in tasks.items():
    X, y = df[feats].values, df[target].values
    rng_boot, rng_perm = np.random.default_rng(0), np.random.default_rng(0)
    r_loo, rm_loo, pred = cv(X, y, make_model, LeaveOneOut())
    r_grp, rm_grp, _ = cv(X, y, make_model, LeaveOneGroupOut(), groups)
    r_dum, _, _ = cv(X, y, lambda: DummyRegressor(), LeaveOneOut())
    r_knn, _, _ = cv(X, y, lambda: KNeighborsRegressor(1), LeaveOneOut())
    boot = []
    for _ in range(2000):
        i = rng_boot.integers(0, len(y), len(y))
        if np.ptp(y[i]) > 0:
            boot.append(r2_score(y[i], pred[i]))
    perm = [cv(X, rng_perm.permutation(y), make_model, LeaveOneOut())[0] for _ in range(200)]
    p_val = (np.sum(np.array(perm) >= r_loo) + 1) / (len(perm) + 1)
    print(f"{name}: nfeat={len(feats)} LOO R2={r_loo:.3f} RMSE={rm_loo:.3f} | "
          f"LOMO R2={r_grp:.3f} RMSE={rm_grp:.3f} | mean-baseline R2={r_dum:.3f} | "
          f"1NN R2={r_knn:.3f} | boot95=[{np.percentile(boot, 2.5):.2f},"
          f"{np.percentile(boot, 97.5):.2f}] | perm p={p_val:.3f}")

print("\nLeakage and redundancy checks")
print("corr(delta_S, Sensitivity)      =", round(df.delta_S.corr(df.Sensitivity_pct), 4))
print("corr(Eads, Rt_298K)             =", round(df.Eads_eV.corr(df.Rt_298K), 4),
      "| slope per eV:", round(np.polyfit(df.Eads_eV, df.Rt_298K, 1)[0], 2))
print("corr(Eads, Delta_H / Delta_G)   =", round(df.Eads_eV.corr(df.Delta_H_eV), 3),
      "/", round(df.Eads_eV.corr(df.Delta_G_eV), 3))
print("corr(Rt_298K, Rt_400K)          =", round(df.Rt_298K.corr(df.Rt_400K), 5))
print("HOMO == -IP:", np.allclose(df.HOMO, -df.IP),
      "| LUMO == -EA:", np.allclose(df.LUMO, -df.EA),
      "| chi == -mu:", np.allclose(df.chi_Electronegativity, -df.mu_ChemPot))
print("theory 1/(kT ln10) at 298 K     =", round(1 / (8.617333e-5 * 298 * np.log(10)), 2))
corr = df[FEATURES_USED].corr().abs().values.copy()
np.fill_diagonal(corr, 0)
print("descriptor pairs with |r| > 0.95:", int((corr > 0.95).sum() // 2))
print("rank of standardised X          :",
      np.linalg.matrix_rank(StandardScaler().fit_transform(df[FEATURES_USED].values), tol=1e-6))

print("\nAblation: drop thermodynamic and response descriptors")
drop = {"Delta_H_eV", "Delta_G_eV", "Delta_G_H_ratio", "delta_S",
        "delta_Eg", "sigma_ratio", "sigma_log"}
for name, (feats, target, make_model) in tasks.items():
    f2 = [f for f in feats if f not in drop]
    X, y = df[f2].values, df[target].values
    r, _, _ = cv(X, y, make_model, LeaveOneOut())
    rg, _, _ = cv(X, y, make_model, LeaveOneGroupOut(), groups)
    print(f"  {name}: n={len(f2)} LOO R2={r:.3f} LOMO R2={rg:.3f}")

print("\nScaler placement: fitted on all data (original) vs inside each fold")
for name, (feats, target, make_model) in tasks.items():
    X, y = df[feats].values, df[target].values
    Xs = StandardScaler().fit_transform(X)
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(Xs):
        m = make_model()
        m.fit(Xs[tr], y[tr])
        pred[te] = m.predict(Xs[te])
    print(f"  {name}: global-scaler LOO R2={r2_score(y, pred):.3f} | "
          f"per-fold LOO R2={cv(X, y, make_model, LeaveOneOut())[0]:.3f}")


print("\nIdentities behind the sensitivity target")
print("max |S% - 100*delta_Eg/Eg_ref|   =", round(np.abs(df.Sensitivity_pct - 100 * df.delta_Eg / df.Eg_ref).max(), 3))
print("max |delta_Eg - (Eg - Eg_ref)|   =", round(np.abs(df.delta_Eg - (df.Eg - df.Eg_ref)).max(), 3))
print("max |Eg - (LUMO - HOMO)|         =", round(np.abs(df.Eg - (df.LUMO - df.HOMO)).max(), 3))
print("max |Eg - (IP - EA)|             =", round(np.abs(df.Eg - (df.IP - df.EA)).max(), 3))
print("hardness vs Eg/2, rows differing by > 0.01:",
      df.loc[(df.eta_Hardness - df.Eg / 2).abs() > 0.01, ["System", "eta_Hardness"]].values.tolist(),
      "(Eg/2 =", df.loc[(df.eta_Hardness - df.Eg / 2).abs() > 0.01, "Eg"].div(2).round(3).tolist(), ")")

print("\nShare of target variance between frameworks (site explains the rest)")
for t in ["Eads_eV", "Sensitivity_pct"]:
    within = df.groupby("MOF_Type")[t].transform("mean")
    print(f"  {t}: {1 - ((df[t] - within) ** 2).sum() / ((df[t] - df[t].mean()) ** 2).sum():.3f}")

from scipy.stats import spearmanr
GROUP_MAP = {
    "Structural": ["C_Cl_bond", "C_O_gas", "M_M_dist", "C_C_bond", "O_O_dist", "C_O_surf",
                   "C_H_bond", "O_H_bond", "Site_binary"],
    "Electronic": ["IP", "EA", "HOMO", "LUMO", "Eg", "mu_ChemPot", "eta_Hardness", "S_Softness",
                   "chi_Electronegativity", "Electrophilicity"],
    "Charge/NBO": ["Metal1_charge", "Metal2_charge", "Avg_metal_charge", "delta_Q",
                   "delta_Avg_metal_charge", "NBO_E2_kcalmol", "NBO_ratio"],
    "Thermodynamic": ["Delta_H_eV", "Delta_G_eV", "Delta_G_H_ratio"],
    "Pristine reference": ["HOMO_ref", "Eg_ref", "eta_ref", "Avg_metal_ref", "NBO_E2_ref", "Dipole_ref"],
    "Response (retained)": ["delta_HOMO", "Dipole_D", "Dipole_change"],
}
print("\nDescriptor analysis (Ridge alpha=1, per-fold scaler; Spearman with bootstrap and LOMO stability)")
for name, feats, target in [("Eads", EADS_FEATURES, "Eads_eV"),
                            ("Sens (strict set)", SENS_STRICT_FEATURES, "Sensitivity_pct")]:
    y = df[target].values
    print(f"\n  {name}: each descriptor group alone")
    for grp, cols in GROUP_MAP.items():
        cols = [c for c in cols if c in feats]
        if not cols:
            continue
        r_l = cv(df[cols].values, y, lambda: Ridge(alpha=1.0), LeaveOneOut())[0]
        r_g = cv(df[cols].values, y, lambda: Ridge(alpha=1.0), LeaveOneGroupOut(), groups)[0]
        print(f"    {grp:<20} n={len(cols):>2}  LOO R2={r_l:>7.3f}  LOMO R2={r_g:>7.3f}")
    rho = {f: spearmanr(df[f], y)[0] for f in feats}
    top = sorted(rho, key=lambda f: -abs(rho[f]))[:6]
    stab = {f: 0 for f in feats}
    for mof in np.unique(groups):
        keep = groups != mof
        sub = {f: np.nan_to_num(spearmanr(df.loc[keep, f], y[keep])[0]) for f in feats}
        for f in sorted(sub, key=lambda f: -abs(sub[f]))[:5]:
            stab[f] += 1
    brng = np.random.default_rng(1)
    print(f"  {name}: top descriptors by |Spearman rho|")
    for f in top:
        bs = []
        for _ in range(1000):
            i = brng.integers(0, len(y), len(y))
            if np.ptp(df[f].values[i]) > 0 and np.ptp(y[i]) > 0:
                bs.append(spearmanr(df[f].values[i], y[i])[0])
        print(f"    {f:<24} rho={rho[f]:>6.2f}  95% [{np.percentile(bs, 2.5):>5.2f},{np.percentile(bs, 97.5):>5.2f}]"
              f"  in top 5 for {stab[f]}/{len(np.unique(groups))} MOF-held-out refits")
