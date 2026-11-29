
"""
Machine-learning prediction of COCl2 sensing descriptors on MOF systems
=======================================================================

Author
    Henry Okon Edet

Description
    Supervised regression pipeline for DFT-derived descriptors of phosgene
    (COCl2) adsorption on Cu2-BTC and its metal-substituted analogues
    (Cu-Ir-BTC, Cu-Ni-BTC, Cu-Pd-BTC, Cu-Pt-BTC). Each MOF is evaluated at two
    adsorption sites (@Cl and @O), giving ten adsorption complexes.

Prediction targets
    1. Adsorption energy, E_ads (eV)
    2. Sensitivity, S (%)
    3. Recovery time, log10(tau), at 298 K and 400 K (evaluated from E_ads
       through the transition-state expression and compared with the tabulated
       values; not predicted by a separate model)

Data source
    Quantum-chemical results transcribed by hand from Tables 3-12 of the
    accompanying dataset document (ML_DATASET_1.docx). All numerical values
    below are reproduced without modification.

Validation protocol
    Leave-one-out (LOO) and leave-one-MOF-out (LOMO) cross-validation, with the
    StandardScaler fitted inside each training fold. Models are compared with
    R^2 and RMSE against a mean predictor and a 1-nearest-neighbour baseline.
    The best model carries a bootstrap 95% interval and a permutation p-value
    for its LOO R^2. Hyperparameters are fixed, not tuned.

Outputs
    Figure1_Dataset_Overview.png
    Figure2_Correlation_Heatmap.png
    Figure3_Prediction_Performance.png
    Figure4_RecoveryTime_DeepDive.png

Usage
    python mof_cocl2_ml_pipeline.py

Dependencies
    numpy, pandas, scipy, scikit-learn, matplotlib, seaborn
"""


# Imports
import warnings

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import pearsonr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


# Dataset construction
print("=" * 50)
print("MOF gas sensing ML pipeline: COCl2 adsorption on MOF systems")
print("=" * 50)

# Each row corresponds to one COCl2 adsorption complex (n = 10).
# Column groups follow the table numbering of the source document.
data = {
    # --- Identification -------------------------------------------------------
    "System": [
        "Cu2-BTC_COCl2@Cl", "Cu2-BTC_COCl2@O",
        "CuIr-BTC_COCl2@Cl", "CuIr-BTC_COCl2@O",
        "CuNi-BTC_COCl2@Cl", "CuNi-BTC_COCl2@O",
        "CuPd-BTC_COCl2@Cl", "CuPd-BTC_COCl2@O",
        "CuPt-BTC_COCl2@Cl", "CuPt-BTC_COCl2@O",
    ],
    "MOF_Type": [
        "Cu2-BTC", "Cu2-BTC",
        "CuIr-BTC", "CuIr-BTC",
        "CuNi-BTC", "CuNi-BTC",
        "CuPd-BTC", "CuPd-BTC",
        "CuPt-BTC", "CuPt-BTC",
    ],
    "Site": ["Cl", "O", "Cl", "O", "Cl", "O", "Cl", "O", "Cl", "O"],

    # --- Table 4: structural bond descriptors ---------------------------------
    "C_Cl_bond": [1.778, 1.780, 1.813, 1.798, 1.789, 1.783, 1.798, 1.795, 1.781, 1.784],
    "C_O_gas":   [1.209, 1.208, 1.197, 1.196, 1.195, 1.207, 1.197, 1.199, 1.193, 1.192],
    "M_M_dist":  [2.729, 2.726, 2.853, 2.852, 2.619, 2.692, 2.653, 2.655, 2.624, 2.627],
    "C_C_bond":  [1.402, 1.402, 1.401, 1.401, 1.401, 1.401, 1.402, 1.402, 1.402, 1.402],
    "O_O_dist":  [2.276, 2.276, 2.299, 2.299, 2.279, 2.276, 2.282, 2.286, 2.289, 2.289],
    "C_O_surf":  [1.233, 1.233, 1.233, 1.234, 1.234, 1.233, 1.233, 1.233, 1.233, 1.233],
    "C_H_bond":  [1.084, 1.084, 1.084, 1.084, 1.084, 1.084, 1.084, 1.084, 1.084, 1.084],
    "O_H_bond":  [0.980, 0.980, 0.980, 0.980, 0.980, 0.980, 0.980, 0.980, 0.980, 0.980],

    # --- Table 5: frontier orbital descriptors --------------------------------
    "IP":   [9.389, 9.429, 9.112, 9.088, 9.418, 9.366, 9.506, 9.494, 9.375, 9.326],
    "EA":   [1.958, 2.006, 2.136, 2.123, 1.874, 1.998, 2.542, 2.540, 1.752, 1.748],
    "HOMO": [-9.389, -9.429, -9.112, -9.088, -9.418, -9.366, -9.506, -9.494, -9.375, -9.326],
    "LUMO": [-1.958, -2.006, -2.136, -2.123, -1.874, -1.998, -2.542, -2.540, -1.752, -1.748],
    "Eg":   [7.431, 7.423, 6.976, 6.965, 7.544, 7.368, 6.964, 6.954, 7.623, 7.578],

    # --- Table 6: global reactivity descriptors -------------------------------
    "mu_ChemPot":           [-5.673, -5.717, -5.624, -5.605, -5.646, -5.682, -6.024, -6.017, -5.563, -5.537],
    "eta_Hardness":         [3.715, 3.711, 3.488, 3.842, 3.772, 3.684, 3.482, 3.477, 3.811, 3.789],
    "S_Softness":           [0.134, 0.134, 0.143, 0.143, 0.132, 0.135, 0.143, 0.143, 0.131, 0.131],
    "chi_Electronegativity": [5.673, 5.717, 5.624, 5.605, 5.646, 5.682, 6.024, 6.017, 5.563, 5.537],

    # --- Table 7: sensing and response descriptors ----------------------------
    "delta_HOMO":  [+0.017, -0.023, -0.050, -0.026, +0.072, +0.124, +0.014, +0.026, -0.013, +0.036],
    "delta_Eg":    [+0.120, +0.112, -0.015, -0.026, -0.086, -0.262, -0.096, -0.106, -0.008, -0.053],
    "sigma_ratio": [0.10, 0.11, 1.34, 1.66, 5.30, 164.0, 6.50, 7.85, 1.17, 2.80],
    "Dipole_D":    [6.75, 8.97, 6.38, 10.02, 4.57, 2.31, 6.01, 6.11, 5.74, 6.17],
    "delta_S":     [+0.016, +0.015, -0.002, -0.003, -0.011, -0.034, -0.013, -0.015, -0.001, -0.006],
    "Sensitivity_pct": [+1.64, +1.53, -0.21, -0.37, -1.13, -3.43, -1.36, -1.50, -0.10, -0.69],

    # --- Table 9: natural population analysis (NPA) metal charges -------------
    "Metal1_charge":    [1.250, 1.133, 0.586, 0.602, 0.763, 0.780, 1.173, 1.176, 0.812, 0.814],
    "Metal2_charge":    [1.146, 1.268, 0.925, 0.944, 0.577, 0.479, 0.941, 0.943, 1.185, 1.154],
    "Avg_metal_charge": [1.198, 1.200, 0.755, 0.773, 0.670, 0.629, 1.057, 1.059, 0.998, 0.984],
    "delta_Q":          [+0.311, +0.313, -0.023, -0.005, -0.093, -0.134, +0.033, +0.035, -0.016, -0.030],

    # --- Table 10: natural bond orbital (NBO) second-order perturbation energy
    "NBO_E2_kcalmol": [119.17, 96.48, 110.74, 109.00, 115.07, 107.40, 113.85, 103.91, 124.28, 126.35],

    # --- Table 11: thermodynamic properties -----------------------------------
    "Delta_H_eV": [-3.35, -3.30, -0.28, -0.37, -0.24, -1.08, -1.50, -1.05, -1.23, -1.13],
    "Delta_G_eV": [-2.87, -2.88, 0.15, 0.10, 0.13, -0.36, -0.93, -0.35, -0.74, -0.73],

    # --- Table 8: target variables --------------------------------------------
    "Eads_eV":      [-2.13, -2.09, -0.33, -0.42, -2.52, -2.48, -2.03, -2.33, -2.37, -2.33],
    "Eads_kcalmol": [-49.18, -48.18, -7.60, -9.74, -58.06, -57.22, -46.87, -53.66, -54.63, -53.82],
    "Rt_298K":      [23.9, 22.8, -6.4, -5.1, 30.5, 29.4, 22.1, 26.6, 27.2, 26.6],
    "Rt_400K":      [14.8, 14.2, -7.8, -6.7, 19.7, 18.7, 13.6, 16.8, 17.2, 16.8],
}

# Reference descriptors of the pristine (gas-free) MOFs, from Tables 3, 5, 6, 7, 9 and 10.
pristine_ref = {
    "Cu2-BTC":  {"HOMO_ref": -9.406, "Eg_ref": 7.311, "eta_ref": 3.655,
                 "Avg_metal_ref": 0.887, "NBO_E2_ref": 109.50, "Dipole_ref": 6.29},
    "CuIr-BTC": {"HOMO_ref": -9.062, "Eg_ref": 6.991, "eta_ref": 3.495,
                 "Avg_metal_ref": 0.778, "NBO_E2_ref": 160.07, "Dipole_ref": 9.62},
    "CuNi-BTC": {"HOMO_ref": -9.490, "Eg_ref": 7.630, "eta_ref": 3.815,
                 "Avg_metal_ref": 0.763, "NBO_E2_ref": 144.54, "Dipole_ref": 5.71},
    "CuPd-BTC": {"HOMO_ref": -9.520, "Eg_ref": 7.060, "eta_ref": 3.530,
                 "Avg_metal_ref": 1.024, "NBO_E2_ref": 203.52, "Dipole_ref": 4.18},
    "CuPt-BTC": {"HOMO_ref": -9.362, "Eg_ref": 7.631, "eta_ref": 3.815,
                 "Avg_metal_ref": 1.014, "NBO_E2_ref": 145.90, "Dipole_ref": 6.52},
}

df = pd.DataFrame(data)
for col in ["HOMO_ref", "Eg_ref", "eta_ref", "Avg_metal_ref", "NBO_E2_ref", "Dipole_ref"]:
    df[col] = df["MOF_Type"].map({k: v[col] for k, v in pristine_ref.items()})

# Derived features
df["delta_Avg_metal_charge"] = df["Avg_metal_charge"] - df["Avg_metal_ref"]
df["Site_binary"] = (df["Site"] == "O").astype(int)
df["Electrophilicity"] = df["mu_ChemPot"] ** 2 / (2 * df["eta_Hardness"])
df["NBO_ratio"] = df["NBO_E2_kcalmol"] / df["NBO_E2_ref"]
df["Dipole_change"] = df["Dipole_D"] - df["Dipole_ref"]
df["sigma_log"] = np.log10(df["sigma_ratio"].clip(lower=0.01))
df["Eg_complex_ref_ratio"] = df["Eg"] / df["Eg_ref"]
df["Delta_G_H_ratio"] = df["Delta_G_eV"] / df["Delta_H_eV"].replace(0, np.nan).fillna(-0.001)

print(f"\nDataset constructed: {df.shape[0]} complexes x {df.shape[1]} features")
print("\nTarget variables:")
print(df[["System", "Eads_eV", "Sensitivity_pct", "Rt_298K", "Rt_400K"]].to_string(index=False))



# Feature groups
STRUCTURAL_FEATURES = [
    "C_Cl_bond", "C_O_gas", "M_M_dist", "C_C_bond", "O_O_dist", "C_O_surf",
    "C_H_bond", "O_H_bond", "Site_binary",
]
ELECTRONIC_FEATURES = [
    "IP", "EA", "HOMO", "LUMO", "Eg", "mu_ChemPot", "eta_Hardness", "S_Softness",
    "chi_Electronegativity", "Electrophilicity",
]
SENSING_FEATURES = [
    "delta_HOMO", "delta_Eg", "sigma_ratio", "sigma_log", "Dipole_D",
    "delta_S", "Dipole_change", "Eg_complex_ref_ratio",
]
CHARGE_NBO_FEATURES = [
    "Metal1_charge", "Metal2_charge", "Avg_metal_charge", "delta_Q",
    "delta_Avg_metal_charge", "NBO_E2_kcalmol", "NBO_ratio",
]
THERMO_FEATURES = ["Delta_H_eV", "Delta_G_eV", "Delta_G_H_ratio"]
REFERENCE_FEATURES = ["HOMO_ref", "Eg_ref", "eta_ref", "Avg_metal_ref", "NBO_E2_ref", "Dipole_ref"]

ALL_FEATURES = (
    STRUCTURAL_FEATURES + ELECTRONIC_FEATURES + SENSING_FEATURES
    + CHARGE_NBO_FEATURES + THERMO_FEATURES + REFERENCE_FEATURES
)

# Remove constant and near-constant columns (standard deviation <= 1e-4).
X_all = df[ALL_FEATURES].copy()
std_mask = X_all.std() > 0.0001
X_all = X_all.loc[:, std_mask]
FEATURES_USED = X_all.columns.tolist()

print(f"\nFeatures after variance filter: {len(FEATURES_USED)}")
print("Feature groups retained:")
for group_name, group_features in [
    ("Structural", STRUCTURAL_FEATURES),
    ("Electronic", ELECTRONIC_FEATURES),
    ("Sensing", SENSING_FEATURES),
    ("Charge/NBO", CHARGE_NBO_FEATURES),
    ("Thermo", THERMO_FEATURES),
    ("Reference", REFERENCE_FEATURES),
]:
    n_retained = sum(f in FEATURES_USED for f in group_features)
    print(f"  {group_name}: {n_retained}")



# Validation helpers

GROUPS = df["MOF_Type"].values   # both sites of one MOF form one group
KB_EV = 8.617333e-5              # Boltzmann constant (eV/K)
NU0 = 1.0e12                     # attempt frequency (1/s)


def cv_evaluate(X_df, y, model_class, model_kwargs, splitter=None, groups=None):
    """Cross-validate with the scaler fitted on the training rows of each fold.

    splitter defaults to leave-one-out; pass LeaveOneGroupOut() with groups for
    leave-one-MOF-out. Returns out-of-sample predictions and a metrics dict.
    """
    splitter = splitter if splitter is not None else LeaveOneOut()
    X_arr = X_df.values
    y_pred = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in splitter.split(X_arr, y, groups):
        model = make_pipeline(StandardScaler(), model_class(**model_kwargs))
        model.fit(X_arr[train_idx], y[train_idx])
        y_pred[test_idx] = model.predict(X_arr[test_idx])
    metrics = {
        "r2": r2_score(y, y_pred),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
        "mae": mean_absolute_error(y, y_pred),
        "pearson_r": pearsonr(y, y_pred)[0],
    }
    return y_pred, metrics


def bootstrap_r2(y, y_pred, n_boot=2000, seed=0):
    """95% bootstrap interval for R^2, resampling (observed, predicted) pairs."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if np.ptp(y[idx]) > 0:
            scores.append(r2_score(y[idx], y_pred[idx]))
    return np.percentile(scores, [2.5, 97.5])


def permutation_pvalue(X_df, y, model_class, model_kwargs, observed_r2,
                       n_perm=200, seed=0):
    """Permutation p-value of the LOO R^2 under shuffled targets."""
    rng = np.random.default_rng(seed)
    null = [cv_evaluate(X_df, rng.permutation(y), model_class, model_kwargs)[1]["r2"]
            for _ in range(n_perm)]
    return (np.sum(np.array(null) >= observed_r2) + 1) / (n_perm + 1)


def run_objective(label, X_df, y, models):
    """Evaluate all models by LOO and LOMO, with baselines and uncertainty."""
    loo, loo_pred, lomo = {}, {}, {}
    for name, (cls, kwargs) in models.items():
        loo_pred[name], loo[name] = cv_evaluate(X_df, y, cls, kwargs)
        _, lomo[name] = cv_evaluate(X_df, y, cls, kwargs, LeaveOneGroupOut(), GROUPS)
    _, base_mean = cv_evaluate(X_df, y, DummyRegressor, {})
    _, base_knn = cv_evaluate(X_df, y, KNeighborsRegressor, {"n_neighbors": 1})

    best = max(loo, key=lambda k: loo[k]["r2"])
    ci_low, ci_high = bootstrap_r2(y, loo_pred[best])
    p_value = permutation_pvalue(X_df, y, *models[best], loo[best]["r2"])

    print(f"\n  {label}: {X_df.shape[1]} descriptors, n = {len(y)}")
    print(f"  {'Model':<14}{'LOO R2':>9}{'LOO RMSE':>11}{'LOMO R2':>10}{'LOMO RMSE':>11}")
    for name in models:
        print(f"  {name:<14}{loo[name]['r2']:>9.3f}{loo[name]['rmse']:>11.4f}"
              f"{lomo[name]['r2']:>10.3f}{lomo[name]['rmse']:>11.4f}")
    print(f"  {'Mean baseline':<14}{base_mean['r2']:>9.3f}{base_mean['rmse']:>11.4f}")
    print(f"  {'1-NN baseline':<14}{base_knn['r2']:>9.3f}{base_knn['rmse']:>11.4f}")
    print(f"  Best by LOO R2: {best}; bootstrap 95% interval [{ci_low:.2f}, {ci_high:.2f}]; "
          f"permutation p = {p_value:.3f}")
    return {"loo": loo, "loo_pred": loo_pred, "lomo": lomo, "best": best,
            "ci": (ci_low, ci_high), "p": p_value,
            "base_mean": base_mean, "base_knn": base_knn}


def train_full(X_df, y, model_class, model_kwargs):
    """Fit a model on the full dataset (used for feature importances only)."""
    model = make_pipeline(StandardScaler(), model_class(**model_kwargs))
    model.fit(X_df.values, y)
    return model


def log10_tau(eads_ev, temperature_k, nu0=NU0):
    """Recovery time from the transition-state expression tau = exp(-Eads/kT)/nu0."""
    return (-eads_ev) / (KB_EV * temperature_k * np.log(10)) - np.log10(nu0)


# Objective 1: adsorption strength, E_ads (eV)
print("\n" + "=" * 70)
print("Objective 1: adsorption strength (Eads, eV)")
print("=" * 70)

EADS_FEATURES = [
    f for f in FEATURES_USED
    if f not in ["delta_S", "Sensitivity_pct", "Rt_298K", "Rt_400K",
                 "sigma_ratio", "sigma_log", "Dipole_change"]
]
X_eads = df[EADS_FEATURES]
y_eads = df["Eads_eV"].values

models_eads = {
    "Ridge":        (Ridge, {"alpha": 1.0}),
    "Lasso":        (Lasso, {"alpha": 0.01}),
    "SVR":          (SVR, {"kernel": "rbf", "C": 10, "gamma": "scale"}),
    "RandomForest": (RandomForestRegressor, {"n_estimators": 100, "random_state": 42}),
    "GBM":          (GradientBoostingRegressor, {"n_estimators": 50, "random_state": 42}),
}

res_eads = run_objective("Adsorption energy", X_eads, y_eads, models_eads)
rf_eads = train_full(X_eads, y_eads, RandomForestRegressor,
                     {"n_estimators": 200, "random_state": 42})
imp_eads = pd.Series(rf_eads[-1].feature_importances_,
                     index=EADS_FEATURES).sort_values(ascending=False)


# Objective 2: sensor performance, sensitivity S (%)
print("\n" + "=" * 70)
print("Objective 2: sensor performance (Sensitivity, %)")
print("=" * 70)

# Sensitivity is 100 * (Eg - Eg_ref) / Eg_ref and Eg = LUMO - HOMO = IP - EA, so the
# band gap and every descriptor that reconstructs it or its change are excluded.
SENS_EXCLUDED = [
    "Rt_298K", "Rt_400K", "delta_S", "delta_Eg", "sigma_ratio", "sigma_log",
    "Eg_complex_ref_ratio", "IP", "EA", "HOMO", "LUMO", "Eg", "mu_ChemPot",
    "eta_Hardness", "S_Softness", "chi_Electronegativity", "Electrophilicity",
]
SENS_FEATURES = [f for f in FEATURES_USED if f not in SENS_EXCLUDED]
X_sens = df[SENS_FEATURES]
y_sens = df["Sensitivity_pct"].values

models_sens = {
    "Ridge":        (Ridge, {"alpha": 0.1}),
    "SVR":          (SVR, {"kernel": "rbf", "C": 5, "gamma": "scale"}),
    "RandomForest": (RandomForestRegressor, {"n_estimators": 100, "random_state": 42}),
    "GBM":          (GradientBoostingRegressor, {"n_estimators": 50, "random_state": 42}),
}

res_sens = run_objective("Sensitivity", X_sens, y_sens, models_sens)
rf_sens = train_full(X_sens, y_sens, RandomForestRegressor,
                     {"n_estimators": 200, "random_state": 42})
imp_sens = pd.Series(rf_sens[-1].feature_importances_,
                     index=SENS_FEATURES).sort_values(ascending=False)


# Objective 3: recovery time, log10(tau) at 298 K and 400 K

print("\n" + "=" * 70)
print("Objective 3: recovery time, log10(tau)")
print("=" * 70)

# log10(tau) follows from Eads, so it is evaluated with the physical relation
# and compared with the tabulated values, not predicted by a separate ML model.
df["Rt_298K_calc"] = log10_tau(df["Eads_eV"], 298.0)
df["Rt_400K_calc"] = log10_tau(df["Eads_eV"], 400.0)

recovery = {}
for temp, col in [(298.0, "Rt_298K"), (400.0, "Rt_400K")]:
    calc, tab = df[f"{col}_calc"].values, df[col].values
    slope, intercept = np.polyfit(-df["Eads_eV"].values, tab, 1)
    recovery[temp] = {
        "max_dev": np.max(np.abs(calc - tab)),
        "mean_dev": np.mean(np.abs(calc - tab)),
        "r": pearsonr(calc, tab)[0],
        "slope": slope,
        "theory_slope": 1.0 / (KB_EV * temp * np.log(10)),
    }
    print(f"\n  T = {temp:.0f} K: formula vs tabulated  r = {recovery[temp]['r']:.4f}  "
          f"mean |dev| = {recovery[temp]['mean_dev']:.2f}  "
          f"max |dev| = {recovery[temp]['max_dev']:.2f} decades")
    print(f"  fitted slope = {slope:.2f} decades/eV  "
          f"(theory 1/(kT ln10) = {recovery[temp]['theory_slope']:.2f})")



# Correlation analysis
print("\n" + "=" * 70)
print("Correlation analysis: key descriptors versus targets")
print("=" * 70)

KEY_DESCRIPTORS = [
    "Eads_eV", "delta_Eg", "delta_Q", "sigma_log", "Dipole_D",
    "eta_Hardness", "HOMO", "Eg", "NBO_E2_kcalmol", "Delta_H_eV",
    "Delta_G_eV", "M_M_dist", "C_Cl_bond",
]
TARGETS = ["Eads_eV", "Sensitivity_pct", "Rt_298K", "Rt_400K"]

corr_matrix = df[KEY_DESCRIPTORS + [t for t in TARGETS if t not in KEY_DESCRIPTORS]].corr()


#  Figures

# ---- Shared plotting helpers ------------------------------------------------
MOF_ORDER = ["Cu2-BTC", "CuIr-BTC", "CuNi-BTC", "CuPd-BTC", "CuPt-BTC"]
MOF_COLORS = dict(zip(MOF_ORDER, ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]))
SITE_MARKERS = {"Cl": "o", "O": "^"}
short_names = [s.replace("_COCl2", "").replace("-BTC", "") for s in df["System"]]
TAU_LABEL = "log$_{10}$($\\tau$) (s)"


def scatter_by_group(ax, x, y, size=110):
    """Scatter coloured by framework, marker by binding site."""
    for mof in MOF_ORDER:
        for site, marker in SITE_MARKERS.items():
            m = ((df["MOF_Type"] == mof) & (df["Site"] == site)).values
            ax.scatter(np.asarray(x)[m], np.asarray(y)[m], s=size, marker=marker,
                       color=MOF_COLORS[mof], edgecolor="k", linewidth=0.7, zorder=3)


def group_legend(ax, loc="best", fontsize=8):
    """Legend for framework colours and site markers."""
    handles = [Line2D([], [], marker="s", linestyle="", color=MOF_COLORS[m], label=m,
                      markeredgecolor="k") for m in MOF_ORDER]
    handles += [Line2D([], [], marker=mk, linestyle="", color="white", markeredgecolor="k",
                       label=f"@{s} site") for s, mk in SITE_MARKERS.items()]
    ax.legend(handles=handles, loc=loc, fontsize=fontsize, framealpha=0.9)


def panel_title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", fontsize=11, fontweight="bold", loc="left")


def r_box(ax, r, note="", x=0.04, y=0.96):
    ax.text(x, y, f"Pearson r = {r:.3f}{note}", transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))


# ---- Figure 1: dataset overview ---------------------------------------------
fig1, axes = plt.subplots(2, 3, figsize=(18, 10.5), layout="constrained")
fig1.suptitle("Figure 1. Dataset overview: 10 COCl$_2$ complexes "
              "(5 frameworks, 2 binding sites each)", fontsize=14, fontweight="bold")
x_pos = np.arange(len(df))

# (a) Standardised targets as a heatmap (no lines between unrelated complexes)
ax = axes[0, 0]
tgt_cols = ["Eads_eV", "Sensitivity_pct", "Rt_298K", "Rt_400K"]
tgt_names = ["Eads", "Sensitivity", "log10(tau) 298 K", "log10(tau) 400 K"]
z = ((df[tgt_cols] - df[tgt_cols].mean()) / df[tgt_cols].std()).T.values
im = ax.imshow(z, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
ax.set_xticks(x_pos)
ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(tgt_names)))
ax.set_yticklabels(tgt_names, fontsize=9)
cb = fig1.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("z-score")
ax.grid(False)
panel_title(ax, "a", "Targets, standardised")

# (b) Adsorption energy per complex
ax = axes[0, 1]
colors_bar = [MOF_COLORS[m] for m in df["MOF_Type"]]
hatches = ["" if s == "Cl" else "//" for s in df["Site"]]
for i, (c, h) in enumerate(zip(colors_bar, hatches)):
    ax.bar(i, df["Eads_eV"].iloc[i], color=c, edgecolor="k", linewidth=0.6, hatch=h)
ax.set_xticks(x_pos)
ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("DFT adsorption energy (eV)")
ax.axhline(0, color="k", lw=0.8)
ax.legend(handles=[Patch(facecolor="white", edgecolor="k", label="@Cl site"),
                   Patch(facecolor="white", edgecolor="k", hatch="//", label="@O site")],
          fontsize=8, loc="lower left")
ax.set_ylim(df["Eads_eV"].min() - 0.75, 0.05)
panel_title(ax, "b", "Adsorption energy per complex")

# (c) Recovery time at the two temperatures
ax = axes[0, 2]
ax.bar(x_pos - 0.2, df["Rt_298K"], width=0.4, label="298 K", color="#e08e45",
       edgecolor="k", lw=0.5)
ax.bar(x_pos + 0.2, df["Rt_400K"], width=0.4, label="400 K", color="#4f9d8c",
       edgecolor="k", lw=0.5)
ax.set_xticks(x_pos)
ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel(TAU_LABEL)
ax.axhline(0, color="k", lw=0.8, linestyle="--")
ax.margins(y=0.18)
ax.legend(fontsize=8, ncol=2, loc="upper left")
panel_title(ax, "c", "Recovery time by temperature")

# (d) Eads versus Delta G
ax = axes[1, 0]
scatter_by_group(ax, df["Delta_G_eV"], df["Eads_eV"])
ax.set_xlabel("Gibbs free energy change $\\Delta$G (eV)")
ax.set_ylabel("DFT adsorption energy (eV)")
r_box(ax, pearsonr(df["Delta_G_eV"], df["Eads_eV"])[0])
group_legend(ax, loc="center left", fontsize=7)
ax.grid(alpha=0.3)
panel_title(ax, "d", "Eads versus $\\Delta$G")

# (e) Band gap change versus sensitivity
ax = axes[1, 1]
scatter_by_group(ax, df["delta_Eg"], df["Sensitivity_pct"])
ax.set_xlabel("Band gap change $\\Delta$Eg (eV)")
ax.set_ylabel("Sensitivity (%)")
r_box(ax, pearsonr(df["delta_Eg"], df["Sensitivity_pct"])[0])
ax.text(0.96, 0.05, "Sensitivity is defined from $\\Delta$Eg,\nso this is an identity, not a result",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, style="italic")
ax.grid(alpha=0.3)
panel_title(ax, "e", "Sensitivity versus $\\Delta$Eg")

# (f) Recovery time versus adsorption energy
ax = axes[1, 2]
ax.scatter(df["Eads_eV"], df["Rt_298K"], label="298 K", color="#e08e45", s=90,
           edgecolor="k", zorder=3)
ax.scatter(df["Eads_eV"], df["Rt_400K"], label="400 K", color="#4f9d8c", s=90,
           marker="s", edgecolor="k", zorder=3)
ax.set_xlabel("DFT adsorption energy (eV)")
ax.set_ylabel(TAU_LABEL)
r_box(ax, pearsonr(df["Eads_eV"], df["Rt_298K"])[0], " (298 K)", x=0.30, y=0.62)
ax.legend(fontsize=8, loc="lower left")
ax.grid(alpha=0.3)
panel_title(ax, "f", "Recovery time versus Eads")

plt.savefig("Figure1_Dataset_Overview.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nFigure 1 saved.")

# ---- Figure 2: correlation heatmap ------------------------------------------
PRETTY = {
    "Eads_eV": "Eads", "delta_Eg": "$\\Delta$Eg", "delta_Q": "$\\Delta$Q",
    "sigma_log": "log conductivity ratio", "Dipole_D": "Dipole moment",
    "eta_Hardness": "Hardness $\\eta$", "HOMO": "HOMO", "Eg": "Band gap Eg",
    "NBO_E2_kcalmol": "NBO E2", "Delta_H_eV": "$\\Delta$H", "Delta_G_eV": "$\\Delta$G",
    "M_M_dist": "M-M distance", "C_Cl_bond": "C-Cl bond length",
    "Sensitivity_pct": "Sensitivity", "Rt_298K": "log10(tau) 298 K",
    "Rt_400K": "log10(tau) 400 K",
}
subset_cols = [c for c in KEY_DESCRIPTORS + ["Sensitivity_pct", "Rt_298K", "Rt_400K"]
               if c in df.columns]
corr_sub = df[subset_cols].corr()
labels = [PRETTY.get(c, c) for c in subset_cols]
mask = np.triu(np.ones_like(corr_sub, dtype=bool), k=1)

fig2, ax = plt.subplots(figsize=(13, 10.5), layout="constrained")
sns.heatmap(corr_sub, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            vmin=-1, vmax=1, linewidths=0.5, ax=ax, annot_kws={"size": 8},
            xticklabels=labels, yticklabels=labels,
            cbar_kws={"label": "Pearson correlation", "shrink": 0.8})
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
ax.grid(False)
ax.set_title("Figure 2. Pearson correlations between descriptors and targets (n = 10)\n"
             "Pairs such as Eads and recovery time, or $\\Delta$Eg and sensitivity, are "
             "related by definition",
             fontsize=12, fontweight="bold", loc="left")
plt.savefig("Figure2_Correlation_Heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure 2 saved.")


# ---- Figure 3: model validation and recovery time relation ------------------
def plot_parity(ax, y_true, y_pred, letter, title, xlabel, ylabel, unit=""):
    """Parity plot with the metrics printed inside the panel."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    pad = 0.08 * (max(y_true.max(), y_pred.max()) - min(y_true.min(), y_pred.min()))
    lims = [min(y_true.min(), y_pred.min()) - pad, max(y_true.max(), y_pred.max()) + pad]
    ax.plot(lims, lims, "k--", lw=1, zorder=1)
    scatter_by_group(ax, y_true, y_pred)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    panel_title(ax, letter, title)
    ax.text(0.04, 0.96, f"R$^2$ = {r2:.3f}\nRMSE = {rmse:.3f} {unit}", transform=ax.transAxes,
            va="top", fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    ax.grid(alpha=0.3)


def plot_model_compare(ax, loo, lomo, letter, title):
    """Grouped bars of LOO and LOMO R2 for every model."""
    names = list(loo.keys())
    x = np.arange(len(names))
    loo_r2 = [loo[n]["r2"] for n in names]
    lomo_r2 = [lomo[n]["r2"] for n in names]
    ax.bar(x - 0.2, loo_r2, width=0.4, label="Leave one out", color="steelblue", edgecolor="k")
    ax.bar(x + 0.2, lomo_r2, width=0.4, label="Leave one MOF out", color="salmon", edgecolor="k")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Cross-validated R$^2$")
    ax.set_ylim(min(lomo_r2 + loo_r2 + [0]) - 0.15, max(loo_r2 + lomo_r2 + [0]) + 0.45)
    ax.legend(loc="upper right", fontsize=8, ncol=1)
    panel_title(ax, letter, title)
    ax.grid(axis="y", alpha=0.3)


def plot_feat_importance(ax, imp_series, letter, title, n=10):
    """Horizontal bar chart of random forest feature importances."""
    top = imp_series.head(n)[::-1]
    ax.barh(range(len(top)), top.values, color=plt.cm.viridis(np.linspace(0.85, 0.2, len(top))))
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.set_xlabel("Random forest importance")
    panel_title(ax, letter, title)
    ax.grid(axis="x", alpha=0.3)


fig3 = plt.figure(figsize=(18, 16), layout="constrained")
fig3.suptitle("Figure 3. Validation of the adsorption energy and sensitivity models, and the recovery time relation",
              fontsize=14, fontweight="bold")
gs3 = gridspec.GridSpec(3, 3, figure=fig3)

best_e, best_s = res_eads["best"], res_sens["best"]
ax = fig3.add_subplot(gs3[0, 0])
plot_parity(ax, y_eads, res_eads["loo_pred"][best_e], "a",
            f"Adsorption energy, {best_e} (leave one out)",
            "DFT adsorption energy (eV)", "Predicted adsorption energy (eV)", "eV")
group_legend(ax, loc="center left", fontsize=7)
plot_model_compare(fig3.add_subplot(gs3[0, 1]), res_eads["loo"], res_eads["lomo"], "b",
                   "Adsorption energy: all models")
plot_feat_importance(fig3.add_subplot(gs3[0, 2]), imp_eads, "c",
                     "Adsorption energy: top descriptors")

ax = fig3.add_subplot(gs3[1, 0])
plot_parity(ax, y_sens, res_sens["loo_pred"][best_s], "d",
            f"Sensitivity, {best_s} (leave one out)",
            "DFT sensitivity (%)", "Predicted sensitivity (%)", "%")
plot_model_compare(fig3.add_subplot(gs3[1, 1]), res_sens["loo"], res_sens["lomo"], "e",
                   "Sensitivity: all models")
plot_feat_importance(fig3.add_subplot(gs3[1, 2]), imp_sens, "f", "Sensitivity: top descriptors")

ax = fig3.add_subplot(gs3[2, 0])
plot_parity(ax, df["Rt_298K"], df["Rt_298K_calc"], "g",
            "Recovery time at 298 K: formula versus table",
            "Tabulated log$_{10}$($\\tau$)", "Formula log$_{10}$($\\tau$)")
ax = fig3.add_subplot(gs3[2, 1])
plot_parity(ax, df["Rt_400K"], df["Rt_400K_calc"], "h",
            "Recovery time at 400 K: formula versus table",
            "Tabulated log$_{10}$($\\tau$)", "Formula log$_{10}$($\\tau$)")
ax = fig3.add_subplot(gs3[2, 2])
e_grid = np.linspace(df["Eads_eV"].min() - 0.1, df["Eads_eV"].max() + 0.1, 50)
ax.plot(e_grid, log10_tau(e_grid, 298.0), color="darkorange", lw=1.5, label="Formula, 298 K")
ax.plot(e_grid, log10_tau(e_grid, 400.0), color="seagreen", lw=1.5, label="Formula, 400 K")
ax.scatter(df["Eads_eV"], df["Rt_298K"], color="darkorange", edgecolor="k", s=80, zorder=3,
           label="Table, 298 K")
ax.scatter(df["Eads_eV"], df["Rt_400K"], color="seagreen", edgecolor="k", s=80, marker="^",
           zorder=3, label="Table, 400 K")
ax.set_xlabel("Adsorption energy (eV)")
ax.set_ylabel("log$_{10}$($\\tau$) (s)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
panel_title(ax, "i", "Recovery time versus adsorption energy")

plt.savefig("Figure3_Prediction_Performance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure 3 saved.")

# ---- Figure 4: recovery time analysis ---------------------------------------
fig4, axes4 = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
fig4.suptitle("Figure 4. Recovery time at 298 K and 400 K", fontsize=14, fontweight="bold")

ax = axes4[0, 0]
lims = [min(df["Rt_298K"].min(), df["Rt_400K"].min()) - 2,
        max(df["Rt_298K"].max(), df["Rt_400K"].max()) + 2]
ax.plot(lims, lims, "k--", lw=1, label="Equal values")
scatter_by_group(ax, df["Rt_298K"], df["Rt_400K"])
ax.set_xlabel("log$_{10}$($\\tau$) at 298 K (s)")
ax.set_ylabel("log$_{10}$($\\tau$) at 400 K (s)")
panel_title(ax, "a", "Effect of temperature")
r_temp, _ = pearsonr(df["Rt_298K"], df["Rt_400K"])
ax.text(0.04, 0.96, f"r = {r_temp:.4f}", transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
group_legend(ax, loc="lower right", fontsize=8)
ax.grid(alpha=0.3)

ax = axes4[0, 1]
x_pos = np.arange(len(df))
ax.bar(x_pos - 0.2, df["Rt_298K_calc"] - df["Rt_298K"], width=0.4, label="298 K",
       color="darkorange", edgecolor="k", lw=0.5)
ax.bar(x_pos + 0.2, df["Rt_400K_calc"] - df["Rt_400K"], width=0.4, label="400 K",
       color="seagreen", edgecolor="k", lw=0.5)
ax.set_xticks(x_pos)
ax.set_xticklabels(short_names, rotation=45, ha="right")
ax.set_ylabel("Formula minus table (decades)")
ax.axhline(0, color="k", lw=0.8)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
panel_title(ax, "b", "Deviation of the formula from the tabulated values")

ax = axes4[1, 0]
ax.plot(e_grid, log10_tau(e_grid, 298.0), color="darkorange", lw=1.5, label="Formula, 298 K")
ax.plot(e_grid, log10_tau(e_grid, 400.0), color="seagreen", lw=1.5, label="Formula, 400 K")
ax.scatter(df["Eads_eV"], df["Rt_298K"], color="darkorange", edgecolor="k", s=90, zorder=3,
           label="Table, 298 K")
ax.scatter(df["Eads_eV"], df["Rt_400K"], color="seagreen", edgecolor="k", s=90, marker="^",
           zorder=3, label="Table, 400 K")
ax.set_xlabel("Adsorption energy (eV)")
ax.set_ylabel("log$_{10}$($\\tau$) (s)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
panel_title(ax, "c", "Recovery time versus adsorption energy")

ax = axes4[1, 1]
t_grid = np.linspace(250, 450, 100)
for i, row in df.iterrows():
    ax.plot(t_grid, log10_tau(row["Eads_eV"], t_grid), color=MOF_COLORS[row["MOF_Type"]],
            linestyle="-" if row["Site"] == "Cl" else "--", lw=1.4)
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("log$_{10}$($\\tau$) (s), formula")
handles = [Line2D([], [], color=MOF_COLORS[m], label=m) for m in MOF_ORDER]
handles += [Line2D([], [], color="k", linestyle="-", label="@Cl site"),
            Line2D([], [], color="k", linestyle="--", label="@O site")]
ax.legend(handles=handles, fontsize=8, ncol=2)
ax.grid(alpha=0.3)
panel_title(ax, "d", "Recovery time versus temperature")

plt.savefig("Figure4_RecoveryTime_DeepDive.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure 4 saved.")


# Summary

print("\n" + "=" * 70)
print("Summary of results")
print("=" * 70)

summary = pd.DataFrame({
    "Objective": ["Adsorption energy", "Sensitivity"],
    "Best_Model": [res_eads["best"], res_sens["best"]],
    "LOO_R2": [res_eads["loo"][res_eads["best"]]["r2"], res_sens["loo"][res_sens["best"]]["r2"]],
    "LOMO_R2": [res_eads["lomo"][res_eads["best"]]["r2"], res_sens["lomo"][res_sens["best"]]["r2"]],
    "LOO_RMSE": [res_eads["loo"][res_eads["best"]]["rmse"], res_sens["loo"][res_sens["best"]]["rmse"]],
    "Mean_baseline_R2": [res_eads["base_mean"]["r2"], res_sens["base_mean"]["r2"]],
    "Boot95_low": [res_eads["ci"][0], res_sens["ci"][0]],
    "Boot95_high": [res_eads["ci"][1], res_sens["ci"][1]],
    "Perm_p": [res_eads["p"], res_sens["p"]],
    "Top_Feature": [imp_eads.index[0], imp_sens.index[0]],
})
print(summary.round(3).to_string(index=False))

strongest = df.loc[df["Eads_eV"].idxmin(), "System"]
weakest = df.loc[df["Eads_eV"].idxmax(), "System"]
print(f"""
Notes
----------------------------------------------------------------------
- n = 10 complexes (5 MOFs x 2 sites). Results are exploratory; LOMO is the
  stricter test because both sites of a MOF are near duplicates.
- Strongest adsorption: {strongest} ({df['Eads_eV'].min():.2f} eV).
  Weakest adsorption: {weakest} ({df['Eads_eV'].max():.2f} eV).
- Recovery time follows from Eads (slope {recovery[298.0]['slope']:.1f} decades/eV
  at 298 K, theory {recovery[298.0]['theory_slope']:.1f}); it is not an independent target.
- Raising the temperature from 298 K to 400 K lowers log10(tau) by
  {(df['Rt_298K'] - df['Rt_400K']).mean():.1f} decades on average.
----------------------------------------------------------------------
""")

print("  Figure1_Dataset_Overview.png")
print("  Figure2_Correlation_Heatmap.png")
print("  Figure3_Prediction_Performance.png")
print("  Figure4_RecoveryTime_DeepDive.png")
print("\nPipeline complete.")
