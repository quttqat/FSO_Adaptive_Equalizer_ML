"""
Machine Learning-Assisted Adaptive Equalizer Selection and Performance Prediction
for Free-Space Optical (FSO) Communication Under Atmospheric Turbulence.

Complete, reproducible, end-to-end pipeline covering:
  Phase 1: Data Inspection & Data Quality Assessment
  Phase 2: Exploratory Data Analysis (EDA)
  Phase 3: Classification (independent `label` and `strict_best` targets)
  Phase 4: Regression (independent BER & MSE targets, log & zero-inflated models,
           plus multi-output secondary experiment)
  Phase 5: Intelligent Equalizer Selection (predicted-only BER/MSE & classification)
  Phase 6: Comparative Analysis, Feature Importance & SHAP Explainability
  Phase 7: Atmospheric Regime Ablation & Per-Regime Generalization Analysis
  Phase 8: Artifact Export (Excel, CSVs, joblib models, high-res PNGs, summary JSON)

All preprocessing, feature scaling, encoding, target transformations, and model
selection are performed strictly using training (and validation for selection)
partitions. The predefined test partition remains untouched until final evaluation.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    import xgboost as xgb

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "PI-LNN_FSO_Dataset - Kaggle.xlsx"
CLEANED_PATH = PROJECT_DIR / "FSO_Cleaned_Dataset.xlsx"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

for _d in (MODELS_DIR, RESULTS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PHYS_FEATURES: List[str] = [
    "visibility_km",
    "Cn2",
    "jitter_std_m",
    "L_m",
    "gamma_ext_per_km",
    "atten_factor",
    "sigma_r2",
    "alpha_gg",
    "beta_gg",
    "scint_index",
    "pointing_loss",
    "Pr_mean_W",
    "snr_db",
    "isi_severity",
]

REGIME_ORDER = ["weak", "moderate", "strong", "severe"]
EQ_ORDER = ["LMS", "NLMS", "RLS", "RLS-DFE"]
BER_COLS = ["ber_LMS", "ber_NLMS", "ber_RLS", "ber_RLS_DFE"]
MSE_COLS = ["mse_LMS", "mse_NLMS", "mse_RLS", "mse_RLS_DFE"]
EQ_TO_BER = dict(zip(EQ_ORDER, BER_COLS))
EQ_TO_MSE = dict(zip(EQ_ORDER, MSE_COLS))
EQ_COLORS = {
    "LMS": "#d62728",
    "NLMS": "#ff7f0e",
    "RLS": "#1f77b4",
    "RLS-DFE": "#2ca02c",
}
REGIME_COLORS = {
    "weak": "#2ca02c",
    "moderate": "#1f77b4",
    "strong": "#ff7f0e",
    "severe": "#d62728",
}

# Consistent scientific matplotlib styling
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
    }
)


# ---------------------------------------------------------------------------
# Custom Wrapper Estimators (pickleable via joblib)
# ---------------------------------------------------------------------------
class TransformedTargetModel(BaseEstimator, RegressorMixin):
    """Wrap a regressor/pipeline with exact invertible target transform (no clipping)."""

    def __init__(self, estimator: Any, transform: str = "none"):
        self.estimator = estimator
        self.transform = transform

    def _fwd(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if self.transform == "log10":
            return np.log10(y)
        if self.transform == "log1p":
            return np.log1p(y)
        return y

    def _inv(self, y_t: np.ndarray) -> np.ndarray:
        y_t = np.asarray(y_t, dtype=float)
        if self.transform == "log10":
            return np.power(10.0, y_t)
        if self.transform == "log1p":
            return np.expm1(y_t)
        return y_t

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, self._fwd(y))
        return self

    def predict(self, X):
        return self._inv(self.estimator_.predict(X))


class ZeroInflatedBERRegressor(BaseEstimator, RegressorMixin):
    """Two-part BER model: P(BER > 0 | X) combined with E[BER | BER > 0, X]."""

    def __init__(
        self,
        classifier: Any,
        regressor: Any,
        mode: str = "expected",
        threshold: float = 0.5,
        use_log1p: bool = False,
    ):
        self.classifier = classifier
        self.regressor = regressor
        self.mode = mode  # "expected" or "gated"
        self.threshold = threshold
        self.use_log1p = use_log1p

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        y_bin = (y > 0).astype(int)
        self.clf_ = clone(self.classifier)
        self.clf_.fit(X, y_bin)
        pos_mask = y_bin == 1
        self.always_zero_ = int(pos_mask.sum()) == 0
        if not self.always_zero_:
            self.reg_ = clone(self.regressor)
            y_pos = y[pos_mask]
            if self.use_log1p:
                y_pos = np.log1p(y_pos)
            if isinstance(X, pd.DataFrame):
                self.reg_.fit(X.iloc[pos_mask], y_pos)
            else:
                self.reg_.fit(np.asarray(X)[pos_mask], y_pos)
        return self

    def predict_parts(self, X) -> Tuple[np.ndarray, np.ndarray]:
        p_nz = self.clf_.predict_proba(X)[:, 1]
        if self.always_zero_:
            return p_nz, np.zeros(len(p_nz), dtype=float)
        y_hat_pos = self.reg_.predict(X)
        if self.use_log1p:
            y_hat_pos = np.expm1(y_hat_pos)
        return p_nz, y_hat_pos

    def predict(self, X):
        p_nz, y_hat_pos = self.predict_parts(X)
        if self.mode == "gated":
            return (p_nz >= self.threshold).astype(float) * y_hat_pos
        return p_nz * y_hat_pos


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = SEED,
) -> Tuple[float, float]:
    """Compute percentile 95% bootstrap CI for a classification/regression metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def safe_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if len(y_true) < 2 or np.std(y_true) == 0:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true, y_pred))
    return {"MAE": float(mae), "RMSE": rmse, "R2": r2}


def compute_clf_metrics(y_true, y_pred) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "Accuracy": float(acc),
        "Balanced_Accuracy": float(bal),
        "Macro_Precision": float(p_mac),
        "Macro_Recall": float(r_mac),
        "Macro_F1": float(f1_mac),
        "Weighted_F1": float(f1_w),
    }


def make_preprocessor(scale: bool, include_regime: bool) -> Any:
    if not include_regime:
        if scale:
            return StandardScaler()
        return "passthrough"
    num_pipe = StandardScaler() if scale else "passthrough"
    cat_pipe = OneHotEncoder(
        categories=[REGIME_ORDER], handle_unknown="ignore", sparse_output=False
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, PHYS_FEATURES),
            ("cat", cat_pipe, ["regime"]),
        ],
        remainder="drop",
    )


def save_fig(name: str):
    path = PLOTS_DIR / name
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Plot saved] {path.name}")


# ---------------------------------------------------------------------------
# Phase 1: Data Inspection & Cleaning
# ---------------------------------------------------------------------------
def phase1_inspect_and_clean() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    print("\n" + "=" * 78)
    print("PHASE 1: DATA INSPECTION & QUALITY ASSESSMENT")
    print("=" * 78)

    wb = openpyxl.load_workbook(DATA_PATH, data_only=True)
    sheet_names = wb.sheetnames
    readme_lines = []
    ws_r = wb["README"]
    for r in range(1, ws_r.max_row + 1):
        vals = [ws_r.cell(r, c).value for c in range(1, ws_r.max_column + 1)]
        if any(v is not None for v in vals):
            readme_lines.append(" | ".join("" if v is None else str(v) for v in vals))

    df = pd.read_excel(DATA_PATH, sheet_name="Full_Dataset", header=2)

    missing_total = int(df.isna().sum().sum())
    exact_dupes = int(df.duplicated().sum())
    id_dupes = int(df["sample_id"].duplicated().sum())

    # Physical / structural audits
    strict_calc = (
        df[MSE_COLS].idxmin(axis=1).str.replace("mse_", "").str.replace("_", "-")
    )
    strict_match = int((df["strict_best"] == strict_calc).sum())

    # Verify complexity margin rule for `label`
    min_mse = df[MSE_COLS].min(axis=1)
    abs_margins = {}
    for eq in EQ_ORDER:
        sub = df[df["label"] == eq]
        if len(sub):
            diff = sub[EQ_TO_MSE[eq]] - min_mse.loc[sub.index]
            abs_margins[eq] = {
                "count": int(len(sub)),
                "min_abs_margin": float(diff.min()),
                "median_abs_margin": float(diff.median()),
                "max_abs_margin": float(diff.max()),
            }

    # Check if margin = 0.0008 reproduces label exactly
    margin_rule_matches = 0
    for idx in df.index:
        m_min = min_mse.loc[idx]
        chosen = None
        for eq in EQ_ORDER:
            if df.loc[idx, EQ_TO_MSE[eq]] <= m_min + 0.0008:
                chosen = eq
                break
        if chosen == df.loc[idx, "label"]:
            margin_rule_matches += 1

    # Zero-BER & granularity check
    zero_ber_stats = {}
    for c in BER_COLS:
        nz = np.sort(df.loc[df[c] > 0, c].unique())
        diffs = np.diff(nz)
        zero_ber_stats[c] = {
            "zeros": int((df[c] == 0).sum()),
            "pct_zeros": float((df[c] == 0).mean() * 100),
            "min_nonzero": float(nz[0]) if len(nz) else None,
            "min_step": float(diffs.min()) if len(diffs) else None,
            "max": float(df[c].max()),
            "n_gt_0_5": int((df[c] > 0.5).sum()),
            "by_regime": {
                r: int((df.loc[df["regime"] == r, c] == 0).sum())
                for r in REGIME_ORDER
            },
        }

    # IQR outlier counts (informational — extreme physical states retained!)
    iqr_rows = []
    for col in PHYS_FEATURES + BER_COLS + MSE_COLS:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        iqr_rows.append(
            {
                "column": col,
                "min": float(s.min()),
                "q1": float(q1),
                "median": float(s.median()),
                "q3": float(q3),
                "max": float(s.max()),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "skewness": float(s.skew()),
                "iqr_outlier_count": n_out,
                "iqr_outlier_pct": round(n_out / len(df) * 100, 2),
                "retained": "Yes (valid physical regime)",
            }
        )
    iqr_df = pd.DataFrame(iqr_rows)

    # Physical consistency checks
    lms_div_mask = df["mse_LMS"] > 1.0
    lms_div_count = int(lms_div_mask.sum())
    lms_div_snr_max = float(df.loc[lms_div_mask, "snr_db"].max())
    lms_ok_snr_min = float(df.loc[~lms_div_mask, "snr_db"].min())
    isi_capped_count = int((df["isi_severity"] == 1.0).sum())
    all_ber_zero = int((df[BER_COLS].sum(axis=1) == 0).sum())
    nz_ber_df = df[df[BER_COLS].sum(axis=1) > 0]
    min_ber_nz = nz_ber_df[BER_COLS].min(axis=1)
    ber_ties_nz = int(
        (nz_ber_df[BER_COLS].eq(min_ber_nz, axis=0).sum(axis=1) > 1).sum()
    )

    # Build cleaned Excel workbook (all 1,600 valid simulated observations preserved)
    audit_rows = [
        ("Sheet names found", str(sheet_names)),
        (
            "Workbook discrepancy",
            "README references 'Regime_Definitions' and 'Model_Results' sheets, which are absent from the provided workbook.",
        ),
        ("Observations (rows)", len(df)),
        ("Columns", df.shape[1]),
        ("Missing values", missing_total),
        ("Exact duplicate rows", exact_dupes),
        ("Duplicate sample_id", id_dupes),
        ("Observations removed", "0 (all extreme values reflect valid severe-turbulence physics)"),
        ("strict_best == argmin(mse_*)", f"{strict_match} / {len(df)}"),
        ("label matches MSE <= min_MSE + 0.0008 (complexity order)", f"{margin_rule_matches} / {len(df)}"),
        ("mse_LMS > 1.0 divergence count", f"{lms_div_count} (all in severe, snr_db <= {lms_div_snr_max:.2f} dB; non-diverged >= {lms_ok_snr_min:.2f} dB)"),
        ("isi_severity == 1.0 capped count", f"{isi_capped_count} (326 severe, 1 strong)"),
        ("BER Monte-Carlo step size", "0.0025 (= 1/400 bits)"),
        ("All 4 BER == 0 rows", f"{all_ber_zero} / {len(df)} ({all_ber_zero/len(df)*100:.2f}%)"),
        ("Non-zero rows with tied min-BER", f"{ber_ties_nz} / {len(nz_ber_df)}"),
        ("Split sizes", str(df["split"].value_counts().to_dict())),
        ("Regime counts", str(df["regime"].value_counts().to_dict())),
        ("label counts", str(df["label"].value_counts().to_dict())),
        ("strict_best counts", str(df["strict_best"].value_counts().to_dict())),
    ]
    audit_df = pd.DataFrame(audit_rows, columns=["Check", "Result"])

    transform_notes = pd.DataFrame(
        [
            ("Physical feature scaling", "StandardScaler fit on train only for Logistic Regression, SVM, Linear Regression, Ridge."),
            ("Categorical regime encoding", "OneHotEncoder(categories=[weak,moderate,strong,severe]) fit on train only (Version 2 ablation only)."),
            ("MSE target transform", "log10(MSE) evaluated vs raw MSE; exact inverse 10**pred used before MAE/RMSE/R2 (no clipping)."),
            ("BER target transform", "log1p(BER) and Two-Part Zero-Inflated models evaluated vs raw BER; exact inverse used (no clipping)."),
            ("Class imbalance handling", "class_weight='balanced' tested against None in CV/val for `label` (2:1) and `strict_best` (245:1 in train). No SMOTE."),
            ("Leakage prevention", "Excluded sample_id, split, ber_*, mse_*, label, strict_best from classification X; excluded label, strict_best, sample_id, split, and other targets from primary regression X."),
        ],
        columns=["Component", "Decision"],
    )

    with pd.ExcelWriter(CLEANED_PATH, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Cleaned_Dataset", index=False)
        audit_df.to_excel(writer, sheet_name="Data_Quality_Audit", index=False)
        iqr_df.to_excel(writer, sheet_name="Summary_and_IQR", index=False)
        transform_notes.to_excel(writer, sheet_name="Transformation_Notes", index=False)

    print(f"  Sheets found: {sheet_names} (NOTE: Regime_Definitions & Model_Results absent)")
    print(f"  Shape: {df.shape} | Missing: {missing_total} | Dupes: {exact_dupes} | ID dupes: {id_dupes}")
    print(f"  Split sizes: {df['split'].value_counts().to_dict()}")
    print(f"  strict_best == argmin(mse_*): {strict_match}/{len(df)}")
    print(f"  label matches delta-MSE <= 0.0008: {margin_rule_matches}/{len(df)}")
    print(f"  mse_LMS > 1.0: {lms_div_count} rows (all severe, snr_db <= {lms_div_snr_max:.2f} dB)")
    print(f"  All 4 BER == 0: {all_ber_zero}/{len(df)} ({all_ber_zero/len(df)*100:.2f}%)")
    print(f"  [Saved] {CLEANED_PATH.name}")

    # Save summary table CSV too
    iqr_df.to_csv(RESULTS_DIR / "dataset_summary_iqr.csv", index=False)

    info = {
        "sheet_names": sheet_names,
        "readme_discrepancy": "README lists Regime_Definitions and Model_Results sheets, but only README and Full_Dataset exist in the provided workbook.",
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_total": missing_total,
        "exact_dupes": exact_dupes,
        "id_dupes": id_dupes,
        "split_counts": df["split"].value_counts().to_dict(),
        "regime_counts": df["regime"].value_counts().to_dict(),
        "label_counts": df["label"].value_counts().to_dict(),
        "strict_best_counts": df["strict_best"].value_counts().to_dict(),
        "strict_best_by_split": pd.crosstab(df["split"], df["strict_best"]).to_dict(),
        "label_by_split": pd.crosstab(df["split"], df["label"]).to_dict(),
        "label_by_regime": pd.crosstab(df["regime"], df["label"]).to_dict(),
        "strict_best_by_regime": pd.crosstab(df["regime"], df["strict_best"]).to_dict(),
        "strict_match_argmin_mse": strict_match,
        "label_margin_rule_matches": margin_rule_matches,
        "label_abs_margins": abs_margins,
        "zero_ber_stats": zero_ber_stats,
        "lms_div_count": lms_div_count,
        "lms_div_snr_max": lms_div_snr_max,
        "lms_ok_snr_min": lms_ok_snr_min,
        "isi_capped_count": isi_capped_count,
        "all_ber_zero": all_ber_zero,
        "ber_ties_nonzero": ber_ties_nz,
        "readme_excerpt": readme_lines[:15],
    }
    return df, info


# ---------------------------------------------------------------------------
# Phase 2: Exploratory Data Analysis
# ---------------------------------------------------------------------------
def phase2_eda(df: pd.DataFrame) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PHASE 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 78)

    # 2.1 Feature distributions (14 physical features)
    fig, axes = plt.subplots(4, 4, figsize=(15, 12))
    axes = axes.ravel()
    for i, col in enumerate(PHYS_FEATURES):
        ax = axes[i]
        sns.histplot(df[col], kde=True, bins=30, ax=ax, color="#2b6cb0", alpha=0.65)
        ax.set_title(f"{col} (skew={df[col].skew():.2f})", fontsize=9.5)
        ax.set_xlabel("")
        ax.set_ylabel("Count" if i % 4 == 0 else "")
    for j in range(len(PHYS_FEATURES), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Distributions of the 14 Continuous Physical Features (N = 1,600)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("01_feature_distributions.png")

    # 2.2 Key features across atmospheric regimes
    key_feats = [
        ("snr_db", "SNR (dB)", False),
        ("scint_index", "Scintillation Index", False),
        ("visibility_km", "Visibility (km)", True),
        ("atten_factor", "Attenuation Factor", False),
        ("pointing_loss", "Pointing Loss Factor", False),
        ("isi_severity", "ISI Severity", False),
        ("sigma_r2", "Rytov Variance (σ_R²)", True),
        ("Cn2", "Refractive Index Structure Cₙ²", True),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (col, title, use_log) in zip(axes.ravel(), key_feats):
        sns.boxplot(
            data=df, x="regime", y=col, order=REGIME_ORDER,
            palette=REGIME_COLORS, ax=ax, fliersize=2.5
        )
        if use_log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Atmospheric Physical Parameters Across Turbulence Regimes", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("02_feature_boxplots_regime.png")

    # 2.3 Pearson & Spearman correlations
    corr_cols = PHYS_FEATURES + BER_COLS + MSE_COLS
    pearson = df[corr_cols].corr(method="pearson")
    spearman = df[corr_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5))
    mask = np.triu(np.ones_like(pearson, dtype=bool))
    sns.heatmap(
        pearson, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0,
        ax=axes[0], square=True, cbar_kws={"shrink": 0.7}, linewidths=0.2
    )
    axes[0].set_title("Pearson Correlation Matrix (Linear)")
    sns.heatmap(
        spearman, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0,
        ax=axes[1], square=True, cbar_kws={"shrink": 0.7}, linewidths=0.2
    )
    axes[1].set_title("Spearman Correlation Matrix (Monotonic / Rank)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45, labelsize=7.5)
        ax.tick_params(axis="y", rotation=0, labelsize=7.5)
    fig.suptitle("Correlation Structure: Physical Features vs. Equalizer BER & MSE", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("03_correlation_pearson_spearman.png")

    # Check top collinear feature pairs (|r| > 0.90) among physical features
    p_phys = df[PHYS_FEATURES].corr(method="pearson")
    collinear = []
    for i in range(len(PHYS_FEATURES)):
        for j in range(i + 1, len(PHYS_FEATURES)):
            r = p_phys.iloc[i, j]
            if abs(r) > 0.85:
                collinear.append(
                    {"feat_1": PHYS_FEATURES[i], "feat_2": PHYS_FEATURES[j], "pearson_r": round(float(r), 4),
                     "spearman_rho": round(float(spearman.loc[PHYS_FEATURES[i], PHYS_FEATURES[j]]), 4)}
                )
    collinear_df = pd.DataFrame(collinear).sort_values("pearson_r", key=abs, ascending=False)
    collinear_df.to_csv(RESULTS_DIR / "high_collinearity_pairs.csv", index=False)

    # 2.4 Equalizer BER & MSE comparison across regimes
    mse_long = df.melt(id_vars=["regime"], value_vars=MSE_COLS, var_name="Equalizer", value_name="MSE")
    mse_long["Equalizer"] = mse_long["Equalizer"].str.replace("mse_", "").str.replace("_", "-")
    ber_long = df.melt(id_vars=["regime"], value_vars=BER_COLS, var_name="Equalizer", value_name="BER")
    ber_long["Equalizer"] = ber_long["Equalizer"].str.replace("ber_", "").str.replace("_", "-")

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    # Overall MSE (log)
    sns.boxplot(data=mse_long, x="Equalizer", y="MSE", order=EQ_ORDER, palette=EQ_COLORS, ax=axes[0, 0], fliersize=2)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Overall MSE Distribution (Log Scale)")

    # MSE by regime (median + IQR)
    mse_med = mse_long.groupby(["regime", "Equalizer"])["MSE"].median().unstack()[EQ_ORDER].loc[REGIME_ORDER]
    for eq in EQ_ORDER:
        axes[0, 1].plot(REGIME_ORDER, mse_med[eq], marker="o", lw=2.2, color=EQ_COLORS[eq], label=eq)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Median MSE Across Atmospheric Regimes (Log Scale)")
    axes[0, 1].set_ylabel("Median MSE")
    axes[0, 1].legend()

    # Mean BER by regime
    ber_mean = ber_long.groupby(["regime", "Equalizer"])["BER"].mean().unstack()[EQ_ORDER].loc[REGIME_ORDER]
    ber_mean.plot(kind="bar", color=[EQ_COLORS[e] for e in EQ_ORDER], ax=axes[1, 0], width=0.78)
    axes[1, 0].set_title("Mean BER Across Atmospheric Regimes")
    axes[1, 0].set_ylabel("Mean BER")
    axes[1, 0].tick_params(axis="x", rotation=0)
    axes[1, 0].legend(title="Equalizer")

    # Nonzero BER distribution
    ber_nz = ber_long[ber_long["BER"] > 0]
    sns.boxplot(data=ber_nz, x="Equalizer", y="BER", order=EQ_ORDER, palette=EQ_COLORS, ax=axes[1, 1], fliersize=2)
    axes[1, 1].set_title("Non-Zero BER Distribution (Excluding Exact Zeros)")
    axes[1, 1].set_ylabel("BER (BER > 0)")

    fig.suptitle("Adaptive Equalizer Performance Comparison Across Atmospheric Regimes", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("04_equalizer_ber_mse_comparison.png")

    # 2.5 Zero-BER frequency + Target class distributions
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    z_df = pd.DataFrame(
        {
            eq: [((df.loc[df["regime"] == r, EQ_TO_BER[eq]] == 0).mean() * 100) for r in REGIME_ORDER]
            for eq in EQ_ORDER
        },
        index=REGIME_ORDER,
    )
    z_df.plot(kind="bar", color=[EQ_COLORS[e] for e in EQ_ORDER], ax=axes[0], width=0.78)
    axes[0].set_title("Exact Zero-BER Frequency by Regime (%)")
    axes[0].set_ylabel("% Samples with BER = 0")
    axes[0].set_ylim(0, 112)
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(fontsize=8)

    ct_label = pd.crosstab(df["regime"], df["label"]).reindex(index=REGIME_ORDER, columns=EQ_ORDER, fill_value=0)
    ct_label.plot(kind="bar", stacked=True, color=[EQ_COLORS[e] for e in EQ_ORDER], ax=axes[1])
    axes[1].set_title("Complexity-Aware `label` by Regime")
    axes[1].set_ylabel("Sample Count")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(fontsize=8)

    ct_strict = pd.crosstab(df["regime"], df["strict_best"]).reindex(index=REGIME_ORDER, columns=EQ_ORDER, fill_value=0)
    ct_strict.plot(kind="bar", stacked=True, color=[EQ_COLORS[e] for e in EQ_ORDER], ax=axes[2])
    axes[2].set_title("Strict Min-MSE `strict_best` by Regime")
    axes[2].set_ylabel("Sample Count")
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(fontsize=8)

    fig.suptitle("Zero-BER Inflation and Classification Target Distributions", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("05_zero_ber_and_class_distributions.png")

    # 2.6 LMS Divergence bifurcation & ISI severity saturation
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for eq in EQ_ORDER:
        axes[0].scatter(
            df["snr_db"], df[EQ_TO_MSE[eq]], s=10, alpha=0.55,
            color=EQ_COLORS[eq], label=eq, edgecolors="none"
        )
    axes[0].axvline(-9.33, color="black", ls="--", lw=1.2, label="LMS divergence threshold (~ -9.3 dB)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Electrical SNR (dB)")
    axes[0].set_ylabel("MSE (log scale)")
    axes[0].set_title("Equalizer MSE vs. SNR: Sharp LMS Divergence Below -9.3 dB")
    axes[0].legend(fontsize=8, markerscale=2)

    for reg in REGIME_ORDER:
        sub = df[df["regime"] == reg]
        axes[1].scatter(sub["scint_index"], sub["isi_severity"], s=14, alpha=0.65, color=REGIME_COLORS[reg], label=reg)
    axes[1].axhline(1.0, color="black", ls="--", lw=1.0, label="Cap = 1.0 (327 samples)")
    axes[1].set_xlabel("Scintillation Index")
    axes[1].set_ylabel("ISI Severity")
    axes[1].set_title("ISI Severity Saturation vs. Scintillation Index")
    axes[1].legend(fontsize=8)

    fig.suptitle("Key Physical Phenomena Discovered During EDA", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("06_lms_divergence_and_isi.png")

    # Summary stats per regime & equalizer
    eq_regime_summary = []
    for reg in REGIME_ORDER:
        sub = df[df["regime"] == reg]
        for eq in EQ_ORDER:
            b = sub[EQ_TO_BER[eq]]
            m = sub[EQ_TO_MSE[eq]]
            eq_regime_summary.append(
                {
                    "regime": reg,
                    "equalizer": eq,
                    "ber_mean": float(b.mean()),
                    "ber_median": float(b.median()),
                    "ber_std": float(b.std()),
                    "ber_zero_pct": float((b == 0).mean() * 100),
                    "mse_mean": float(m.mean()),
                    "mse_median": float(m.median()),
                    "mse_max": float(m.max()),
                }
            )
    pd.DataFrame(eq_regime_summary).to_csv(RESULTS_DIR / "eda_equalizer_regime_summary.csv", index=False)

    print(f"  High-collinearity pairs (|r|>0.85): {len(collinear_df)}")
    return {
        "collinear_pairs": collinear_df.to_dict(orient="records"),
        "eq_regime_summary": eq_regime_summary,
    }


# ---------------------------------------------------------------------------
# Phase 3: Classification Pipeline
# ---------------------------------------------------------------------------
def build_clf_candidates(include_regime: bool, n_splits: int) -> List[Tuple[str, Pipeline, Dict]]:
    # Build compact classifier candidate grids for faster ablation if V2
    cands = [
        (
            "Logistic Regression",
            Pipeline([
                ("prep", make_preprocessor(scale=True, include_regime=include_regime)),
                ("model", LogisticRegression(max_iter=3000, random_state=SEED)),
            ]),
            {"model__C": [0.1, 1.0, 10.0, 50.0], "model__class_weight": [None, "balanced"]},
        ),
        (
            "Decision Tree",
            Pipeline([
                ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                ("model", DecisionTreeClassifier(random_state=SEED)),
            ]),
            {
                "model__max_depth": [4, 6, 8, 12, None],
                "model__min_samples_leaf": [1, 2, 5],
                "model__class_weight": [None, "balanced"],
            },
        ),
        (
            "Random Forest",
            Pipeline([
                ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                ("model", RandomForestClassifier(random_state=SEED, n_jobs=1)),
            ]),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 12],
                "model__class_weight": [None, "balanced"],
            },
        ),
        (
            "SVM (RBF)",
            Pipeline([
                ("prep", make_preprocessor(scale=True, include_regime=include_regime)),
                ("model", SVC(kernel="rbf", probability=True, random_state=SEED)),
            ]),
            {
                "model__C": [1.0, 10.0, 50.0],
                "model__gamma": ["scale", 0.1],
                "model__class_weight": [None, "balanced"],
            },
        ),
    ]
    if HAS_XGB:
        cands.append(
            (
                "XGBoost",
                Pipeline([
                    ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                    (
                        "model",
                        xgb.XGBClassifier(
                            objective="multi:softprob",
                            eval_metric="mlogloss",
                            random_state=SEED,
                            n_jobs=1,
                            verbosity=0,
                        ),
                    ),
                ]),
                {
                    "model__n_estimators": [150, 250],
                    "model__max_depth": [3, 5],
                    "model__learning_rate": [0.05],
                },
            )
        )
    else:
        cands.append(
            (
                "Gradient Boosting",
                Pipeline([
                    ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                    ("model", GradientBoostingClassifier(random_state=SEED)),
                ]),
                {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [3, 5],
                    "model__learning_rate": [0.05, 0.1],
                },
            )
        )
    return cands


def run_classification_for_target(
    df: pd.DataFrame,
    target_col: str,
    include_regime: bool = False,
    tag: str = "phys14",
) -> Tuple[pd.DataFrame, Dict[str, Any], Any, LabelEncoder]:
    feat_cols = PHYS_FEATURES + (["regime"] if include_regime else [])
    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    te = df[df["split"] == "test"].copy()

    le = LabelEncoder()
    # Fit strictly on all classes appearing in training target
    y_tr = le.fit_transform(tr[target_col])
    # Map val/test (note: strict_best classes in val/test are subset of train classes)
    y_va = le.transform(va[target_col])
    y_te = le.transform(te[target_col])
    classes = list(le.classes_)

    min_class_count = int(pd.Series(y_tr).value_counts().min())
    n_splits = min(5, max(2, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    candidates = build_clf_candidates(include_regime, n_splits)
    rows = []
    fitted = {}

    for name, pipe, grid in candidates:
        t0 = time.perf_counter()
        gs = GridSearchCV(
            pipe, grid, scoring="f1_macro", cv=cv, n_jobs=1, refit=True
        )
        gs.fit(tr[feat_cols], y_tr)
        fit_time = time.perf_counter() - t0
        best_est = gs.best_estimator_

        # Validation evaluation (for model selection)
        pred_va = best_est.predict(va[feat_cols])
        m_va = compute_clf_metrics(y_va, pred_va)

        # Held-out test evaluation (reported honestly AFTER selection)
        t_inf = time.perf_counter()
        pred_te = best_est.predict(te[feat_cols])
        inf_ms = (time.perf_counter() - t_inf) / len(te) * 1000.0
        m_te = compute_clf_metrics(y_te, pred_te)

        # Bootstrap 95% CIs on test
        acc_lo, acc_hi = bootstrap_metric_ci(y_te, pred_te, accuracy_score, n_boot=1000)
        f1_lo, f1_hi = bootstrap_metric_ci(
            y_te, pred_te, lambda a, b: f1_score(a, b, average="macro", zero_division=0), n_boot=1000
        )

        # Also note macro-F1 strictly on test-present classes (important for strict_best where LMS has 0 test rows)
        present_labels = sorted(np.unique(y_te))
        f1_mac_present = float(
            f1_score(y_te, pred_te, labels=present_labels, average="macro", zero_division=0)
        )

        row = {
            "target": target_col,
            "feature_set": tag,
            "model": name,
            "cv_splits": n_splits,
            "cv_macro_f1": float(gs.best_score_),
            "val_accuracy": m_va["Accuracy"],
            "val_bal_accuracy": m_va["Balanced_Accuracy"],
            "val_macro_f1": m_va["Macro_F1"],
            "val_weighted_f1": m_va["Weighted_F1"],
            "test_accuracy": m_te["Accuracy"],
            "test_acc_ci_lo": acc_lo,
            "test_acc_ci_hi": acc_hi,
            "test_bal_accuracy": m_te["Balanced_Accuracy"],
            "test_macro_precision": m_te["Macro_Precision"],
            "test_macro_recall": m_te["Macro_Recall"],
            "test_macro_f1": m_te["Macro_F1"],
            "test_macro_f1_present": f1_mac_present,
            "test_f1_ci_lo": f1_lo,
            "test_f1_ci_hi": f1_hi,
            "test_weighted_f1": m_te["Weighted_F1"],
            "fit_time_s": round(fit_time, 3),
            "inf_ms_per_sample": round(inf_ms, 4),
            "best_params": json.dumps(gs.best_params_),
        }
        rows.append(row)
        fitted[name] = {
            "estimator": best_est,
            "pred_va": pred_va,
            "pred_te": pred_te,
            "row": row,
        }
        print(
            f"  [{target_col}|{tag}] {name:20s} | CV F1={gs.best_score_:.4f} "
            f"| Val F1={m_va['Macro_F1']:.4f} Acc={m_va['Accuracy']:.4f} "
            f"| Test F1={m_te['Macro_F1']:.4f} (present={f1_mac_present:.4f}) Acc={m_te['Accuracy']:.4f}",
            flush=True,
        )

    res_df = pd.DataFrame(rows).sort_values(
        ["val_macro_f1", "val_accuracy"], ascending=False
    ).reset_index(drop=True)
    best_name = res_df.loc[0, "model"]
    best_obj = fitted[best_name]

    # Per-class report on test for best model
    report_dict = classification_report(
        y_te, best_obj["pred_te"], labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0
    )

    # Per-regime performance on test for best model
    per_reg = []
    for reg in REGIME_ORDER:
        mask = te["regime"].values == reg
        if mask.sum() == 0:
            continue
        yt_r = y_te[mask]
        yp_r = best_obj["pred_te"][mask]
        pres = sorted(np.unique(np.concatenate([yt_r, yp_r])))
        per_reg.append(
            {
                "target": target_col,
                "feature_set": tag,
                "model": best_name,
                "regime": reg,
                "n_samples": int(mask.sum()),
                "accuracy": float(accuracy_score(yt_r, yp_r)),
                "macro_f1_present": float(f1_score(yt_r, yp_r, labels=pres, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(yt_r, yp_r, average="weighted", zero_division=0)),
            }
        )

    details = {
        "best_model_name": best_name,
        "classes": classes,
        "y_te": y_te.tolist(),
        "pred_te": best_obj["pred_te"].tolist(),
        "y_va": y_va.tolist(),
        "pred_va": best_obj["pred_va"].tolist(),
        "classification_report": report_dict,
        "confusion_matrix_test": confusion_matrix(
            y_te, best_obj["pred_te"], labels=list(range(len(classes)))
        ).tolist(),
        "per_regime_test": per_reg,
        "best_row": best_obj["row"],
    }
    return res_df, details, best_obj["estimator"], le


def phase3_classification(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n" + "=" * 78)
    print("PHASE 3: CLASSIFICATION MODEL DEVELOPMENT (14 PHYSICAL FEATURES)")
    print("=" * 78)

    all_dfs = []
    artifacts = {}
    summary = {}
    for target in ["label", "strict_best"]:
        res_df, details, best_est, le = run_classification_for_target(
            df, target, include_regime=False, tag="phys14"
        )
        all_dfs.append(res_df)
        summary[target] = details
        artifacts[target] = {"estimator": best_est, "le": le, "res_df": res_df}

        # Save best model via joblib
        model_file = MODELS_DIR / f"clf_{target}_best.joblib"
        joblib.dump(
            {
                "model": best_est,
                "label_encoder": le,
                "features": PHYS_FEATURES,
                "target": target,
                "model_name": details["best_model_name"],
            },
            model_file,
        )
        print(f"  [Model saved] {model_file.name} ({details['best_model_name']})")

    clf_all = pd.concat(all_dfs, ignore_index=True)
    clf_all.to_csv(RESULTS_DIR / "classification_results.csv", index=False)

    # Save per-regime classification table
    pr_rows = summary["label"]["per_regime_test"] + summary["strict_best"]["per_regime_test"]
    pd.DataFrame(pr_rows).to_csv(RESULTS_DIR / "classification_per_regime.csv", index=False)

    # Plot 07: Model comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    for ax, tgt, title in zip(
        axes,
        ["label", "strict_best"],
        ["Target 1: `label` (Complexity-Aware)", "Target 2: `strict_best` (Strict Min-MSE)"],
    ):
        sub = clf_all[clf_all["target"] == tgt].copy()
        x = np.arange(len(sub))
        w = 0.25
        ax.bar(x - w, sub["val_macro_f1"], w, label="Val Macro F1", color="#90cdf4")
        ax.bar(x, sub["test_macro_f1"], w, label="Test Macro F1 (all train cls)", color="#2b6cb0")
        ax.bar(x + w, sub["test_accuracy"], w, label="Test Accuracy", color="#2f855a")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model"], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.legend(fontsize=8, loc="lower right")
        for i, v in enumerate(sub["test_macro_f1"]):
            ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
    fig.suptitle("Classification Model Comparison (14 Physical Features, Held-Out Test Set)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("07_clf_model_comparison.png")

    # Plot 08: Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, tgt in zip(axes, ["label", "strict_best"]):
        det = summary[tgt]
        cm = np.array(det["confusion_matrix_test"])
        cls = det["classes"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cls, yticklabels=cls, ax=ax, cbar=False)
        ax.set_title(f"{tgt} — {det['best_model_name']}\n(Test Acc={det['best_row']['test_accuracy']:.3f}, Macro F1={det['best_row']['test_macro_f1']:.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Held-Out Test Confusion Matrices (Best Validation-Selected Classifiers)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig("08_clf_confusion_matrices.png")

    # Plot 09: Per-regime classification performance
    pr_df = pd.DataFrame(pr_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, tgt in zip(axes, ["label", "strict_best"]):
        sub = pr_df[pr_df["target"] == tgt].set_index("regime").loc[REGIME_ORDER]
        x = np.arange(len(REGIME_ORDER))
        ax.bar(x - 0.18, sub["accuracy"], 0.36, label="Accuracy", color="#2f855a")
        ax.bar(x + 0.18, sub["macro_f1_present"], 0.36, label="Macro F1 (present classes)", color="#2b6cb0")
        ax.set_xticks(x)
        ax.set_xticklabels(REGIME_ORDER)
        ax.set_ylim(0, 1.12)
        ax.set_title(f"{tgt} ({summary[tgt]['best_model_name']})")
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        for i, v in enumerate(sub["accuracy"]):
            ax.text(i - 0.18, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    fig.suptitle("Classification Performance by Atmospheric Regime (Test Set)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("09_clf_per_regime_performance.png")

    return summary, artifacts


# ---------------------------------------------------------------------------
# Phase 4: Regression Pipeline (MSE & BER + Two-Part + Multi-Output)
# ---------------------------------------------------------------------------
def build_reg_candidates(include_regime: bool) -> List[Tuple[str, Pipeline, Dict]]:
    cands = [
        (
            "Linear Regression",
            Pipeline([
                ("prep", make_preprocessor(scale=True, include_regime=include_regime)),
                ("model", LinearRegression()),
            ]),
            {},
        ),
        (
            "Random Forest",
            Pipeline([
                ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                ("model", RandomForestRegressor(random_state=SEED, n_jobs=1)),
            ]),
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [None, 12],
            },
        ),
        (
            "Gradient Boosting",
            Pipeline([
                ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                ("model", GradientBoostingRegressor(random_state=SEED)),
            ]),
            {
                "model__n_estimators": [120, 220],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05],
            },
        ),
    ]
    if HAS_XGB:
        cands.append(
            (
                "XGBoost",
                Pipeline([
                    ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                    (
                        "model",
                        xgb.XGBRegressor(
                            objective="reg:squarederror",
                            random_state=SEED,
                            n_jobs=1,
                            verbosity=0,
                        ),
                    ),
                ]),
                {
                    "model__n_estimators": [150, 250],
                    "model__max_depth": [3, 5],
                    "model__learning_rate": [0.05],
                },
            )
        )
    return cands


def fit_single_target_regression(
    df: pd.DataFrame,
    target_col: str,
    target_type: str,  # "MSE" or "BER"
    include_regime: bool = False,
    tag: str = "phys14",
    run_two_part: bool = True,
) -> Tuple[List[Dict], Dict[str, Any], Any, np.ndarray, np.ndarray]:
    feat_cols = PHYS_FEATURES + (["regime"] if include_regime else [])
    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    te = df[df["split"] == "test"].copy()

    X_tr, y_tr = tr[feat_cols], tr[target_col].values.astype(float)
    X_va, y_va = va[feat_cols], va[target_col].values.astype(float)
    X_te, y_te = te[feat_cols], te[target_col].values.astype(float)

    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    transforms = ["none", "log10"] if target_type == "MSE" else ["none", "log1p"]

    rows = []
    candidates_fitted = []

    for tfm in transforms:
        y_tr_t = np.log10(y_tr) if tfm == "log10" else (np.log1p(y_tr) if tfm == "log1p" else y_tr)
        for name, pipe, grid in build_reg_candidates(include_regime):
            t0 = time.perf_counter()
            if grid:
                gs = GridSearchCV(
                    pipe, grid, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=1, refit=True
                )
                gs.fit(X_tr, y_tr_t)
                best_base = gs.best_estimator_
                best_params = gs.best_params_
            else:
                best_base = clone(pipe)
                best_base.fit(X_tr, y_tr_t)
                best_params = {}
            fit_time = time.perf_counter() - t0
            print(f"    -> {target_col} | {tag} | {tfm:5s} | {name:18s} ({fit_time:.1f}s)", flush=True)

            wrapper = TransformedTargetModel(best_base, transform=tfm)
            # Mark fitted without refitting
            wrapper.estimator_ = best_base

            pred_va = wrapper.predict(X_va)
            pred_te = wrapper.predict(X_te)

            # Handle extreme Linear Regression overflow on log10 MSE honestly (keep finiteness check)
            if not np.all(np.isfinite(pred_va)) or not np.all(np.isfinite(pred_te)):
                m_va = {"MAE": float("inf"), "RMSE": float("inf"), "R2": float("-inf")}
                m_te = {"MAE": float("inf"), "RMSE": float("inf"), "R2": float("-inf")}
            else:
                m_va = safe_reg_metrics(y_va, pred_va)
                m_te = safe_reg_metrics(y_te, pred_te)

            row = {
                "target": target_col,
                "target_type": target_type,
                "feature_set": tag,
                "model": name,
                "transform": tfm,
                "val_MAE": m_va["MAE"],
                "val_RMSE": m_va["RMSE"],
                "val_R2": m_va["R2"],
                "test_MAE": m_te["MAE"],
                "test_RMSE": m_te["RMSE"],
                "test_R2": m_te["R2"],
                "fit_time_s": round(fit_time, 3),
                "best_params": json.dumps(best_params),
            }
            rows.append(row)
            candidates_fitted.append((row, wrapper, pred_va, pred_te))

    # Two-part / Zero-Inflated BER models
    if target_type == "BER" and run_two_part:
        clf_pipe = Pipeline([
            ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
            ("model", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)),
        ])
        reg_candidates_zi = [
            (
                "ZeroInflated RF",
                RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=1),
            ),
            (
                "ZeroInflated GBR",
                GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED),
            ),
        ]
        if HAS_XGB:
            reg_candidates_zi.append(
                (
                    "ZeroInflated XGB",
                    xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=SEED, n_jobs=1, verbosity=0),
                )
            )
        for zi_name, zi_reg in reg_candidates_zi:
            for mode in ["expected", "gated"]:
                t0 = time.perf_counter()
                reg_pipe = Pipeline([
                    ("prep", make_preprocessor(scale=False, include_regime=include_regime)),
                    ("model", zi_reg),
                ])
                zi = ZeroInflatedBERRegressor(
                    classifier=clf_pipe, regressor=reg_pipe, mode=mode, threshold=0.5, use_log1p=False
                )
                zi.fit(X_tr, y_tr)
                fit_time = time.perf_counter() - t0
                pred_va = zi.predict(X_va)
                pred_te = zi.predict(X_te)
                m_va = safe_reg_metrics(y_va, pred_va)
                m_te = safe_reg_metrics(y_te, pred_te)
                row = {
                    "target": target_col,
                    "target_type": target_type,
                    "feature_set": tag,
                    "model": f"{zi_name} ({mode})",
                    "transform": "two_part",
                    "val_MAE": m_va["MAE"],
                    "val_RMSE": m_va["RMSE"],
                    "val_R2": m_va["R2"],
                    "test_MAE": m_te["MAE"],
                    "test_RMSE": m_te["RMSE"],
                    "test_R2": m_te["R2"],
                    "fit_time_s": round(fit_time, 3),
                    "best_params": json.dumps({"mode": mode}),
                }
                rows.append(row)
                candidates_fitted.append((row, zi, pred_va, pred_te))

    # Select best model strictly by lowest validation RMSE
    candidates_fitted.sort(key=lambda x: x[0]["val_RMSE"])
    best_row, best_model, best_pred_va, best_pred_te = candidates_fitted[0]

    print(
        f"  [{target_col:12s}|{tag}] BEST: {best_row['model']} ({best_row['transform']}) "
        f"| Val RMSE={best_row['val_RMSE']:.6f} R2={best_row['val_R2']:.4f} "
        f"| Test RMSE={best_row['test_RMSE']:.6f} MAE={best_row['test_MAE']:.6f} R2={best_row['test_R2']:.4f}"
    )

    return rows, best_row, best_model, best_pred_va, best_pred_te


def phase4_regression(df: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 78)
    print("PHASE 4: REGRESSION MODEL DEVELOPMENT (INDIVIDUAL + TWO-PART + MULTI-OUTPUT)")
    print("=" * 78)

    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    te = df[df["split"] == "test"].copy()

    all_rows = []
    best_models = {}
    preds_va = pd.DataFrame(index=va.index)
    preds_te = pd.DataFrame(index=te.index)
    per_regime_rows = []

    # MSE targets
    print("\n--- Experiment B: MSE Prediction ---")
    for col in MSE_COLS:
        rows, best_row, best_model, p_va, p_te = fit_single_target_regression(
            df, col, "MSE", include_regime=False, tag="phys14", run_two_part=False
        )
        all_rows.extend(rows)
        best_models[col] = {"row": best_row, "model": best_model}
        preds_va[col] = p_va
        preds_te[col] = p_te

        mpath = MODELS_DIR / f"reg_{col}_best.joblib"
        joblib.dump({"model": best_model, "features": PHYS_FEATURES, "target": col, "meta": best_row}, mpath)

        for reg in REGIME_ORDER:
            mask = te["regime"].values == reg
            m = safe_reg_metrics(te[col].values[mask], p_te[mask])
            per_regime_rows.append(
                {"target": col, "target_type": "MSE", "model": best_row["model"], "transform": best_row["transform"],
                 "regime": reg, "n_samples": int(mask.sum()), **m}
            )

    # BER targets
    print("\n--- Experiment A: BER Prediction (Standard + Log1p + Zero-Inflated Two-Part) ---")
    for col in BER_COLS:
        rows, best_row, best_model, p_va, p_te = fit_single_target_regression(
            df, col, "BER", include_regime=False, tag="phys14", run_two_part=True
        )
        all_rows.extend(rows)
        best_models[col] = {"row": best_row, "model": best_model}
        preds_va[col] = p_va
        preds_te[col] = p_te

        mpath = MODELS_DIR / f"reg_{col}_best.joblib"
        joblib.dump({"model": best_model, "features": PHYS_FEATURES, "target": col, "meta": best_row}, mpath)

        for reg in REGIME_ORDER:
            mask = te["regime"].values == reg
            m = safe_reg_metrics(te[col].values[mask], p_te[mask])
            per_regime_rows.append(
                {"target": col, "target_type": "BER", "model": best_row["model"], "transform": best_row["transform"],
                 "regime": reg, "n_samples": int(mask.sum()), **m}
            )

    # Secondary Experiment: Multi-output regression (documented separately)
    print("\n--- Secondary Experiment: Multi-Output Random Forest & MultiOutput XGBoost ---")
    mo_rows = []
    for ttype, cols, tfm in [("MSE", MSE_COLS, "log10"), ("BER", BER_COLS, "none")]:
        y_tr_m = np.log10(tr[cols].values) if tfm == "log10" else tr[cols].values
        mo_rf = RandomForestRegressor(n_estimators=250, random_state=SEED, n_jobs=1)
        mo_rf.fit(tr[PHYS_FEATURES], y_tr_m)
        p_te_m = np.power(10.0, mo_rf.predict(te[PHYS_FEATURES])) if tfm == "log10" else mo_rf.predict(te[PHYS_FEATURES])
        p_va_m = np.power(10.0, mo_rf.predict(va[PHYS_FEATURES])) if tfm == "log10" else mo_rf.predict(va[PHYS_FEATURES])
        for j, c in enumerate(cols):
            mv = safe_reg_metrics(va[c].values, p_va_m[:, j])
            mt = safe_reg_metrics(te[c].values, p_te_m[:, j])
            mo_rows.append({
                "target": c, "target_type": ttype, "model": "MultiOutput RandomForest",
                "transform": tfm, "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
                "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"],
            })
        if HAS_XGB:
            mo_xgb = MultiOutputRegressor(
                xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=SEED, n_jobs=1, verbosity=0)
            )
            mo_xgb.fit(tr[PHYS_FEATURES], y_tr_m)
            p_te_x = np.power(10.0, mo_xgb.predict(te[PHYS_FEATURES])) if tfm == "log10" else mo_xgb.predict(te[PHYS_FEATURES])
            p_va_x = np.power(10.0, mo_xgb.predict(va[PHYS_FEATURES])) if tfm == "log10" else mo_xgb.predict(va[PHYS_FEATURES])
            for j, c in enumerate(cols):
                mv = safe_reg_metrics(va[c].values, p_va_x[:, j])
                mt = safe_reg_metrics(te[c].values, p_te_x[:, j])
                mo_rows.append({
                    "target": c, "target_type": ttype, "model": "MultiOutput XGBoost",
                    "transform": tfm, "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
                    "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"],
                })
    mo_df = pd.DataFrame(mo_rows)
    mo_df.to_csv(RESULTS_DIR / "regression_multioutput_results.csv", index=False)

    reg_df = pd.DataFrame(all_rows)
    reg_df.to_csv(RESULTS_DIR / "regression_results.csv", index=False)
    pr_df = pd.DataFrame(per_regime_rows)
    pr_df.to_csv(RESULTS_DIR / "regression_per_regime.csv", index=False)

    # Save test predictions for transparency
    preds_out = te[["sample_id", "regime", "label", "strict_best"] + BER_COLS + MSE_COLS].copy()
    for c in BER_COLS + MSE_COLS:
        preds_out[f"pred_{c}"] = preds_te[c].values
    preds_out.to_csv(RESULTS_DIR / "test_regression_predictions.csv", index=False)

    # ---- Plots for Phase 4 ----
    # Plot 10: Model comparison (best transform per algorithm on Test R² & RMSE)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    for i, col in enumerate(["mse_LMS", "mse_RLS_DFE", "ber_LMS", "ber_RLS_DFE"]):
        ax = axes.ravel()[i]
        sub = reg_df[reg_df["target"] == col].sort_values("val_RMSE").head(6)
        labels = [f"{r['model']}\n({r['transform']})" for _, r in sub.iterrows()]
        colors = ["#2b6cb0" if j == 0 else "#90cdf4" for j in range(len(sub))]
        bars = ax.barh(labels[::-1], sub["test_RMSE"].values[::-1], color=colors[::-1])
        ax.set_title(f"{col} — Top 6 Models (Test RMSE, lower is better)")
        ax.set_xlabel("Test RMSE (original units)")
        for bar, r2v in zip(bars, sub["test_R2"].values[::-1]):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    f"  R²={r2v:.3f}", va="center", fontsize=8)
    fig.suptitle("Regression Model Comparison Across Transforms & Two-Part Models", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("10_reg_model_comparison.png")

    # Plot 11: Actual vs Predicted MSE (log-log)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
    for ax, col, eq in zip(axes.ravel(), MSE_COLS, EQ_ORDER):
        yt = te[col].values
        yp = preds_te[col].values
        row = best_models[col]["row"]
        for reg in REGIME_ORDER:
            m = te["regime"].values == reg
            ax.scatter(yt[m], np.maximum(yp[m], 1e-8), s=22, alpha=0.72, color=REGIME_COLORS[reg], label=reg)
        lo = min(yt.min(), np.maximum(yp, 1e-8).min()) * 0.7
        hi = max(yt.max(), np.maximum(yp, 1e-8).max()) * 1.4
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal (y=x)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Actual MSE")
        ax.set_ylabel("Predicted MSE")
        ax.set_title(f"{eq}: {row['model']} ({row['transform']})\nTest R²={row['test_R2']:.4f}, RMSE={row['test_RMSE']:.5f}")
        ax.legend(fontsize=7.5)
    fig.suptitle("Actual vs. Predicted MSE on Held-Out Test Set (Log-Log Axes)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("11_reg_actual_vs_predicted_mse.png")

    # Plot 12: Actual vs Predicted BER
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
    for ax, col, eq in zip(axes.ravel(), BER_COLS, EQ_ORDER):
        yt = te[col].values
        yp = preds_te[col].values
        row = best_models[col]["row"]
        for reg in REGIME_ORDER:
            m = te["regime"].values == reg
            ax.scatter(yt[m], yp[m], s=22, alpha=0.72, color=REGIME_COLORS[reg], label=reg)
        lo = min(yt.min(), yp.min()) - 0.02
        hi = max(yt.max(), yp.max()) + 0.03
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal (y=x)")
        ax.set_xlabel("Actual BER")
        ax.set_ylabel("Predicted BER")
        ax.set_title(f"{eq}: {row['model']} ({row['transform']})\nTest R²={row['test_R2']:.4f}, RMSE={row['test_RMSE']:.4f}")
        ax.legend(fontsize=7.5)
    fig.suptitle("Actual vs. Predicted BER on Held-Out Test Set", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("12_reg_actual_vs_predicted_ber.png")

    # Plot 13: Residuals for representative targets (mse_RLS_DFE, ber_RLS_DFE)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for row_idx, (col, title_lbl) in enumerate([("mse_RLS_DFE", "MSE (RLS-DFE)"), ("ber_RLS_DFE", "BER (RLS-DFE)")]):
        yt = te[col].values
        yp = preds_te[col].values
        resid = yt - yp
        axes[row_idx, 0].scatter(yp, resid, s=18, alpha=0.65, c=[REGIME_COLORS[r] for r in te["regime"]])
        axes[row_idx, 0].axhline(0, color="k", ls="--", lw=1.1)
        axes[row_idx, 0].set_xlabel(f"Predicted {title_lbl}")
        axes[row_idx, 0].set_ylabel("Residual (Actual − Predicted)")
        axes[row_idx, 0].set_title(f"Residual Scatter: {title_lbl}")
        sns.histplot(resid, kde=True, bins=30, ax=axes[row_idx, 1], color="#4a5568")
        axes[row_idx, 1].axvline(0, color="red", ls="--", lw=1.1)
        axes[row_idx, 1].set_xlabel("Residual (Actual − Predicted)")
        axes[row_idx, 1].set_title(f"Residual Distribution: {title_lbl}")
    fig.suptitle("Residual Diagnostics for Best RLS-DFE Regression Models (Test Set)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("13_reg_residuals.png")

    # Plot 14: Per-regime RMSE
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, ttype in zip(axes, ["MSE", "BER"]):
        sub = pr_df[pr_df["target_type"] == ttype].pivot(index="regime", columns="target", values="RMSE").loc[REGIME_ORDER]
        cols_order = MSE_COLS if ttype == "MSE" else BER_COLS
        sub = sub[cols_order]
        sub.columns = EQ_ORDER
        sub.plot(kind="bar", color=[EQ_COLORS[e] for e in EQ_ORDER], ax=ax, width=0.78)
        if ttype == "MSE":
            ax.set_yscale("log")
        ax.set_title(f"Test RMSE by Atmospheric Regime ({ttype})")
        ax.set_ylabel("RMSE" + (" (log scale)" if ttype == "MSE" else ""))
        ax.tick_params(axis="x", rotation=0)
        ax.legend(fontsize=8)
    fig.suptitle("Regression Error Scaling Across Atmospheric Turbulence Regimes", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("14_reg_per_regime_rmse.png")

    best_summary = {col: best_models[col]["row"] for col in MSE_COLS + BER_COLS}
    return best_summary, preds_te, preds_va


# ---------------------------------------------------------------------------
# Phase 5: Intelligent Equalizer Selection & Phase 6 Comparison
# ---------------------------------------------------------------------------
def evaluate_selection_policy(
    te: pd.DataFrame,
    chosen_eq: np.ndarray,
    policy_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    n = len(te)
    actual_ber_mat = te[BER_COLS].values
    actual_mse_mat = te[MSE_COLS].values
    eq_idx = {e: i for i, e in enumerate(EQ_ORDER)}

    sel_idx = np.array([eq_idx[e] for e in chosen_eq])
    ach_ber = actual_ber_mat[np.arange(n), sel_idx]
    ach_mse = actual_mse_mat[np.arange(n), sel_idx]
    min_ber = actual_ber_mat.min(axis=1)
    min_mse = actual_mse_mat.min(axis=1)
    regret_ber = ach_ber - min_ber
    regret_mse = ach_mse - min_mse

    true_strict = te["strict_best"].values
    true_label = te["label"].values
    true_minber_first = np.array([EQ_ORDER[i] for i in np.argmin(actual_ber_mat, axis=1)])

    # Tie-aware optimal checks (did chosen equalizer actually achieve minimum?)
    opt_ber_hit = (ach_ber <= min_ber + 1e-12)
    opt_mse_hit = (ach_mse <= min_mse + 1e-12)

    overall = {
        "policy": policy_name,
        "acc_vs_label": float((chosen_eq == true_label).mean()),
        "acc_vs_strict_best": float((chosen_eq == true_strict).mean()),
        "acc_vs_argmin_ber_exact": float((chosen_eq == true_minber_first).mean()),
        "optimal_ber_hit_rate": float(opt_ber_hit.mean()),
        "optimal_mse_hit_rate": float(opt_mse_hit.mean()),
        "mean_actual_BER": float(ach_ber.mean()),
        "median_actual_BER": float(np.median(ach_ber)),
        "mean_actual_MSE": float(ach_mse.mean()),
        "median_actual_MSE": float(np.median(ach_mse)),
        "mean_BER_regret": float(regret_ber.mean()),
        "median_BER_regret": float(np.median(regret_ber)),
        "max_BER_regret": float(regret_ber.max()),
        "mean_MSE_regret": float(regret_mse.mean()),
        "median_MSE_regret": float(np.median(regret_mse)),
        "max_MSE_regret": float(regret_mse.max()),
        "_regret_ber_vec": regret_ber,
        "_regret_mse_vec": regret_mse,
    }

    per_reg = []
    for reg in REGIME_ORDER:
        m = te["regime"].values == reg
        per_reg.append({
            "policy": policy_name,
            "regime": reg,
            "n_samples": int(m.sum()),
            "acc_vs_label": float((chosen_eq[m] == true_label[m]).mean()),
            "acc_vs_strict_best": float((chosen_eq[m] == true_strict[m]).mean()),
            "optimal_ber_hit_rate": float(opt_ber_hit[m].mean()),
            "mean_actual_BER": float(ach_ber[m].mean()),
            "mean_actual_MSE": float(ach_mse[m].mean()),
            "mean_BER_regret": float(regret_ber[m].mean()),
            "mean_MSE_regret": float(regret_mse[m].mean()),
        })
    return overall, per_reg


def phase5_selection(
    df: pd.DataFrame,
    clf_artifacts: Dict[str, Any],
    preds_te: pd.DataFrame,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PHASE 5 & 6: INTELLIGENT EQUALIZER SELECTION & COMPARATIVE ANALYSIS")
    print("=" * 78)

    te = df[df["split"] == "test"].copy()
    X_te = te[PHYS_FEATURES]

    # 1. Classification-based selections
    le_lbl = clf_artifacts["label"]["le"]
    sel_clf_label = le_lbl.inverse_transform(clf_artifacts["label"]["estimator"].predict(X_te))
    le_str = clf_artifacts["strict_best"]["le"]
    sel_clf_strict = le_str.inverse_transform(clf_artifacts["strict_best"]["estimator"].predict(X_te))

    # 2. Predicted-BER argmin selection (STRICTLY using predicted BER!)
    pred_ber_mat = preds_te[BER_COLS].values
    sel_reg_ber = np.array([EQ_ORDER[i] for i in np.argmin(pred_ber_mat, axis=1)])

    # 3. Predicted-MSE argmin selection (STRICTLY using predicted MSE!)
    pred_mse_mat = preds_te[MSE_COLS].values
    sel_reg_mse = np.array([EQ_ORDER[i] for i in np.argmin(pred_mse_mat, axis=1)])

    # 4. Complexity-aware label derived from PREDICTED MSE + discovered margin 0.0008
    sel_reg_mse_margin = []
    for row in pred_mse_mat:
        m_min = row.min()
        chosen = EQ_ORDER[-1]
        for j, eq in enumerate(EQ_ORDER):
            if row[j] <= m_min + 0.0008:
                chosen = eq
                break
        sel_reg_mse_margin.append(chosen)
    sel_reg_mse_margin = np.array(sel_reg_mse_margin)

    # 5. Oracles & Fixed baselines
    actual_ber_mat = te[BER_COLS].values
    actual_mse_mat = te[MSE_COLS].values
    oracle_min_ber = np.array([EQ_ORDER[i] for i in np.argmin(actual_ber_mat, axis=1)])
    oracle_min_mse = te["strict_best"].values
    oracle_label = te["label"].values

    policies = [
        ("Clf: label (best)", sel_clf_label),
        ("Clf: strict_best (best)", sel_clf_strict),
        ("Reg: argmin(pred BER)", sel_reg_ber),
        ("Reg: argmin(pred MSE)", sel_reg_mse),
        ("Reg: pred MSE + 0.0008 margin", sel_reg_mse_margin),
        ("Baseline: Always LMS", np.array(["LMS"] * len(te))),
        ("Baseline: Always NLMS", np.array(["NLMS"] * len(te))),
        ("Baseline: Always RLS", np.array(["RLS"] * len(te))),
        ("Baseline: Always RLS-DFE", np.array(["RLS-DFE"] * len(te))),
        ("Oracle: True Label", oracle_label),
        ("Oracle: True Min-MSE", oracle_min_mse),
        ("Oracle: True Min-BER", oracle_min_ber),
    ]

    ov_rows = []
    pr_rows = []
    regret_vecs = {}
    for pname, chosen in policies:
        ov, pr = evaluate_selection_policy(te, chosen, pname)
        regret_vecs[pname] = {
            "ber": ov.pop("_regret_ber_vec"),
            "mse": ov.pop("_regret_mse_vec"),
        }
        ov_rows.append(ov)
        pr_rows.extend(pr)
        print(
            f"  {pname:30s} | Acc(lbl)={ov['acc_vs_label']:.3f} Acc(str)={ov['acc_vs_strict_best']:.3f} "
            f"OptBER={ov['optimal_ber_hit_rate']:.3f} | MeanBER={ov['mean_actual_BER']:.5f} "
            f"RegretBER={ov['mean_BER_regret']:.5f} | MeanMSE={ov['mean_actual_MSE']:.5f} RegretMSE={ov['mean_MSE_regret']:.5f}"
        )

    sel_df = pd.DataFrame(ov_rows)
    sel_pr_df = pd.DataFrame(pr_rows)
    sel_df.to_csv(RESULTS_DIR / "equalizer_selection_results.csv", index=False)
    sel_pr_df.to_csv(RESULTS_DIR / "equalizer_selection_per_regime.csv", index=False)

    # Wilcoxon signed-rank tests between ML selection strategies on BER & MSE regret
    wilcoxon_tests = []
    pairs = [
        ("Clf: label (best)", "Reg: argmin(pred MSE)", "mse"),
        ("Clf: strict_best (best)", "Reg: argmin(pred MSE)", "mse"),
        ("Reg: argmin(pred BER)", "Reg: argmin(pred MSE)", "ber"),
        ("Clf: label (best)", "Reg: argmin(pred BER)", "ber"),
        ("Reg: argmin(pred MSE)", "Baseline: Always RLS-DFE", "mse"),
        ("Reg: argmin(pred MSE)", "Baseline: Always LMS", "mse"),
    ]
    for p1, p2, metric in pairs:
        diff = regret_vecs[p1][metric] - regret_vecs[p2][metric]
        if np.allclose(diff, 0):
            stat_val, p_val = 0.0, 1.0
        else:
            res = stats.wilcoxon(diff)
            stat_val, p_val = float(res.statistic), float(res.pvalue)
        wilcoxon_tests.append({
            "policy_A": p1, "policy_B": p2, "metric": f"{metric.upper()}_regret",
            "mean_diff_A_minus_B": float(diff.mean()),
            "wilcoxon_stat": stat_val, "p_value": p_val,
        })
    pd.DataFrame(wilcoxon_tests).to_csv(RESULTS_DIR / "selection_wilcoxon_tests.csv", index=False)

    # Confusion matrices for regression-based selection
    cm_ber = confusion_matrix(oracle_min_ber, sel_reg_ber, labels=EQ_ORDER)
    cm_mse = confusion_matrix(oracle_min_mse, sel_reg_mse, labels=EQ_ORDER)

    # Plot 15: Selection Comparison (Confusion matrices + Regret by policy & regime)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    sns.heatmap(cm_ber, annot=True, fmt="d", cmap="Oranges", xticklabels=EQ_ORDER, yticklabels=EQ_ORDER, ax=axes[0, 0], cbar=False)
    axes[0, 0].set_title(f"BER-Regression Selection vs. True argmin(BER)\nExact={float((sel_reg_ber==oracle_min_ber).mean()):.3f}, OptBER Hit={float(sel_df.loc[sel_df['policy']=='Reg: argmin(pred BER)','optimal_ber_hit_rate'].values[0]):.3f}")
    axes[0, 0].set_xlabel("Predicted Selection")
    axes[0, 0].set_ylabel("Actual argmin(BER)")

    sns.heatmap(cm_mse, annot=True, fmt="d", cmap="Greens", xticklabels=EQ_ORDER, yticklabels=EQ_ORDER, ax=axes[0, 1], cbar=False)
    axes[0, 1].set_title(f"MSE-Regression Selection vs. True strict_best\nExact={float((sel_reg_mse==oracle_min_mse).mean()):.3f}, OptMSE Hit={float(sel_df.loc[sel_df['policy']=='Reg: argmin(pred MSE)','optimal_mse_hit_rate'].values[0]):.3f}")
    axes[0, 1].set_xlabel("Predicted Selection")
    axes[0, 1].set_ylabel("Actual argmin(MSE)")

    ml_policies = [
        "Clf: label (best)", "Clf: strict_best (best)",
        "Reg: argmin(pred BER)", "Reg: argmin(pred MSE)",
        "Reg: pred MSE + 0.0008 margin", "Baseline: Always RLS-DFE",
    ]
    sub_ml = sel_df[sel_df["policy"].isin(ml_policies)].set_index("policy").loc[ml_policies]
    y_pos = np.arange(len(ml_policies))
    axes[1, 0].barh(y_pos, sub_ml["mean_BER_regret"], color="#ed8936", alpha=0.88)
    axes[1, 0].set_yticks(y_pos)
    axes[1, 0].set_yticklabels(ml_policies, fontsize=8.5)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Mean BER Regret (Actual Selected − Min Actual)")
    axes[1, 0].set_title("Mean BER Regret (Lower is Better)")
    for i, v in enumerate(sub_ml["mean_BER_regret"]):
        axes[1, 0].text(v, i, f" {v:.5f}", va="center", fontsize=8)

    axes[1, 1].barh(y_pos, sub_ml["mean_MSE_regret"], color="#38a169", alpha=0.88)
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(ml_policies, fontsize=8.5)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Mean MSE Regret (Actual Selected − Min Actual)")
    axes[1, 1].set_title("Mean MSE Regret (Lower is Better)")
    for i, v in enumerate(sub_ml["mean_MSE_regret"]):
        axes[1, 1].text(v, i, f" {v:.5f}", va="center", fontsize=8)

    fig.suptitle("Intelligent Equalizer Selection: Classification vs. Regression-Based Policies (Test Set)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("15_selection_comparison.png")

    return {
        "overall": ov_rows,
        "per_regime": pr_rows,
        "wilcoxon_tests": wilcoxon_tests,
        "cm_reg_ber": cm_ber.tolist(),
        "cm_reg_mse": cm_mse.tolist(),
    }


# ---------------------------------------------------------------------------
# Phase 6: Feature Importance & SHAP Explainability
# ---------------------------------------------------------------------------
def phase6_feature_importance(df: pd.DataFrame) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PHASE 6: FEATURE IMPORTANCE & SHAP EXPLAINABILITY")
    print("=" * 78)

    tr = df[df["split"] == "train"].copy()
    te = df[df["split"] == "test"].copy()
    X_tr, X_te = tr[PHYS_FEATURES], te[PHYS_FEATURES]

    # Dedicated clean RF models for consistent impurity + permutation comparison
    le_lbl = LabelEncoder()
    y_lbl_tr = le_lbl.fit_transform(tr["label"])
    y_lbl_te = le_lbl.transform(te["label"])

    rf_lbl = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)
    rf_lbl.fit(X_tr, y_lbl_tr)
    perm_lbl = permutation_importance(
        rf_lbl, X_te, y_lbl_te, scoring="f1_macro", n_repeats=20, random_state=SEED, n_jobs=1
    )

    le_str = LabelEncoder()
    y_str_tr = le_str.fit_transform(tr["strict_best"])
    y_str_te = le_str.transform(te["strict_best"])
    rf_str = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1)
    rf_str.fit(X_tr, y_str_tr)
    perm_str = permutation_importance(
        rf_str, X_te, y_str_te, scoring="f1_macro", n_repeats=20, random_state=SEED, n_jobs=1
    )

    rf_mse = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)
    rf_mse.fit(X_tr, np.log10(tr["mse_RLS_DFE"].values))
    perm_mse = permutation_importance(
        rf_mse, X_te, np.log10(te["mse_RLS_DFE"].values), scoring="r2", n_repeats=20, random_state=SEED, n_jobs=1
    )

    rf_ber = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)
    rf_ber.fit(X_tr, tr["ber_RLS_DFE"].values)
    perm_ber = permutation_importance(
        rf_ber, X_te, te["ber_RLS_DFE"].values, scoring="r2", n_repeats=20, random_state=SEED, n_jobs=1
    )

    fi_df = pd.DataFrame({
        "feature": PHYS_FEATURES,
        "rf_imp_label": rf_lbl.feature_importances_,
        "perm_imp_label": perm_lbl.importances_mean,
        "rf_imp_strict_best": rf_str.feature_importances_,
        "perm_imp_strict_best": perm_str.importances_mean,
        "rf_imp_log10_mse_RLS_DFE": rf_mse.feature_importances_,
        "perm_imp_log10_mse_RLS_DFE": perm_mse.importances_mean,
        "rf_imp_ber_RLS_DFE": rf_ber.feature_importances_,
        "perm_imp_ber_RLS_DFE": perm_ber.importances_mean,
    })

    # SHAP TreeExplainer
    shap_available = False
    if HAS_SHAP:
        try:
            shap_dict = {}
            for key, model_obj, is_clf in [
                ("label", rf_lbl, True),
                ("log10_mse_RLS_DFE", rf_mse, False),
                ("ber_RLS_DFE", rf_ber, False),
            ]:
                exp = shap.TreeExplainer(model_obj)
                sv = exp.shap_values(X_te)
                if is_clf:
                    # Shape can be list of arrays OR (n_samples, n_features, n_classes)
                    if isinstance(sv, list):
                        mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
                    else:
                        sv_arr = np.asarray(sv)
                        if sv_arr.ndim == 3:
                            mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
                        else:
                            mean_abs = np.abs(sv_arr).mean(axis=0)
                else:
                    sv_arr = np.asarray(sv)
                    mean_abs = np.abs(sv_arr).mean(axis=0)
                fi_df[f"shap_mean_abs_{key}"] = mean_abs
                shap_dict[key] = sv
            shap_available = True
            print("  SHAP TreeExplainer succeeded for label, log10(mse_RLS_DFE), ber_RLS_DFE.")
        except Exception as e:
            print(f"  [WARN] SHAP TreeExplainer failed: {e}")

    fi_df = fi_df.sort_values("perm_imp_label", ascending=False).reset_index(drop=True)
    fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Also compute univariate Spearman correlation with log10(mse_RLS_DFE) and ber_RLS_DFE for side-by-side discussion
    sp_mse = [float(stats.spearmanr(df[f], df["mse_RLS_DFE"]).statistic) for f in fi_df["feature"]]
    sp_ber = [float(stats.spearmanr(df[f], df["ber_RLS_DFE"]).statistic) for f in fi_df["feature"]]
    fi_df["spearman_mse_RLS_DFE"] = sp_mse
    fi_df["spearman_ber_RLS_DFE"] = sp_ber
    fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Plot 16: RF vs Permutation Importance
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    panels = [
        ("rf_imp_label", "perm_imp_label", "Classification: `label`"),
        ("rf_imp_strict_best", "perm_imp_strict_best", "Classification: `strict_best`"),
        ("rf_imp_log10_mse_RLS_DFE", "perm_imp_log10_mse_RLS_DFE", "Regression: log10(mse_RLS_DFE)"),
        ("rf_imp_ber_RLS_DFE", "perm_imp_ber_RLS_DFE", "Regression: ber_RLS_DFE"),
    ]
    for ax, (rf_col, p_col, title) in zip(axes.ravel(), panels):
        sub = fi_df.sort_values(p_col, ascending=True).tail(10)
        y = np.arange(len(sub))
        ax.barh(y - 0.18, sub[rf_col], 0.35, label="RF Impurity", color="#90cdf4")
        ax.barh(y + 0.18, sub[p_col], 0.35, label="Permutation (Test)", color="#2b6cb0")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["feature"], fontsize=8.5)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Top 10 Physical Features: Random Forest Impurity vs. Test Permutation Importance", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("16_feature_importance_comparison.png")

    # Plot 17: SHAP importance & beeswarm for regression targets
    if shap_available:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
        for ax, col_name, title in zip(
            axes,
            ["shap_mean_abs_label", "shap_mean_abs_log10_mse_RLS_DFE", "shap_mean_abs_ber_RLS_DFE"],
            ["SHAP Mean |Value|: `label`", "SHAP Mean |Value|: log10(mse_RLS_DFE)", "SHAP Mean |Value|: ber_RLS_DFE"],
        ):
            sub = fi_df.sort_values(col_name, ascending=True).tail(10)
            ax.barh(sub["feature"], sub[col_name], color="#6b46c1", alpha=0.85)
            ax.set_title(title)
            ax.set_xlabel("Mean |SHAP value|")
        fig.suptitle("SHAP Global Feature Attribution (TreeExplainer on Held-Out Test Set)", fontsize=13.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        save_fig("17_shap_summary_plots.png")

        # Separate beeswarm for log10(mse_RLS_DFE)
        plt.figure(figsize=(9, 6))
        shap.summary_plot(shap_dict["log10_mse_RLS_DFE"], X_te, show=False, max_display=12)
        plt.title("SHAP Beeswarm: log10(mse_RLS_DFE) on Held-Out Test Set", fontweight="bold", pad=12)
        save_fig("17b_shap_beeswarm_mse_rls_dfe.png")

    top_label = fi_df.sort_values("perm_imp_label", ascending=False)["feature"].head(5).tolist()
    print(f"  Top 5 features (label permutation): {top_label}")
    return {
        "shap_available": shap_available,
        "table": fi_df.to_dict(orient="records"),
        "top5_label_perm": top_label,
    }


# ---------------------------------------------------------------------------
# Phase 7: Atmospheric Regime Ablation Study
# ---------------------------------------------------------------------------
def phase7_regime_ablation(
    df: pd.DataFrame,
    p3_v1: Dict[str, Any],
    p4_v1: Dict[str, Any],
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PHASE 7: ATMOSPHERIC REGIME ABLATION STUDY (V1: 14 PHYS vs. V2: + REGIME)")
    print("=" * 78)

    ablation_rows = []
    # Classification (reuse exact V1 results; train V2 with +regime on identical splits)
    for target in ["label", "strict_best"]:
        det_v1 = p3_v1[target]
        _, det_v2, _, _ = run_classification_for_target(df, target, include_regime=True, tag="V2_phys14+regime")
        ablation_rows.append({
            "task": f"Clf: {target}",
            "metric": "Macro F1 (test)",
            "v1_model": det_v1["best_model_name"],
            "v1_val": float(det_v1["best_row"]["val_macro_f1"]),
            "v1_test": float(det_v1["best_row"]["test_macro_f1"]),
            "v2_model": det_v2["best_model_name"],
            "v2_val": float(det_v2["best_row"]["val_macro_f1"]),
            "v2_test": float(det_v2["best_row"]["test_macro_f1"]),
            "delta_test_v2_minus_v1": float(det_v2["best_row"]["test_macro_f1"] - det_v1["best_row"]["test_macro_f1"]),
        })
        ablation_rows.append({
            "task": f"Clf: {target}",
            "metric": "Accuracy (test)",
            "v1_model": det_v1["best_model_name"],
            "v1_val": float(det_v1["best_row"]["val_accuracy"]),
            "v1_test": float(det_v1["best_row"]["test_accuracy"]),
            "v2_model": det_v2["best_model_name"],
            "v2_val": float(det_v2["best_row"]["val_accuracy"]),
            "v2_test": float(det_v2["best_row"]["test_accuracy"]),
            "delta_test_v2_minus_v1": float(det_v2["best_row"]["test_accuracy"] - det_v1["best_row"]["test_accuracy"]),
        })

    # Regression (reuse exact V1 results; train V2 with +regime on identical splits)
    for col in MSE_COLS + BER_COLS:
        ttype = "MSE" if col.startswith("mse") else "BER"
        b1 = p4_v1[col]
        _, b2, _, _, _ = fit_single_target_regression(
            df, col, ttype, include_regime=True, tag="V2_phys14+regime", run_two_part=(ttype == "BER")
        )
        ablation_rows.append({
            "task": f"Reg: {col}",
            "metric": "RMSE (test)",
            "v1_model": f"{b1['model']} ({b1['transform']})",
            "v1_val": float(b1["val_RMSE"]),
            "v1_test": float(b1["test_RMSE"]),
            "v2_model": f"{b2['model']} ({b2['transform']})",
            "v2_val": float(b2["val_RMSE"]),
            "v2_test": float(b2["test_RMSE"]),
            "delta_test_v2_minus_v1": float(b2["test_RMSE"] - b1["test_RMSE"]),
        })

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(RESULTS_DIR / "regime_ablation.csv", index=False)

    # Plot 18: Regime Ablation comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    clf_abl = abl_df[abl_df["task"].str.startswith("Clf:")]
    x = np.arange(len(clf_abl))
    labels = [f"{r['task']}\n{r['metric']}" for _, r in clf_abl.iterrows()]
    axes[0].bar(x - 0.18, clf_abl["v1_test"], 0.36, label="V1: 14 Physical", color="#3182ce")
    axes[0].bar(x + 0.18, clf_abl["v2_test"], 0.36, label="V2: 14 Physical + Regime", color="#dd6b20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Classification Ablation (Test Set, Higher = Better)")
    axes[0].legend(fontsize=8)

    reg_abl = abl_df[abl_df["task"].str.startswith("Reg:")].copy()
    reg_abl["rel_pct"] = (reg_abl["v2_test"] - reg_abl["v1_test"]) / np.maximum(reg_abl["v1_test"], 1e-12) * 100
    colors = ["#2f855a" if v < 0 else "#c53030" for v in reg_abl["rel_pct"]]
    axes[1].barh(reg_abl["task"], reg_abl["rel_pct"], color=colors, alpha=0.85)
    axes[1].axvline(0, color="k", lw=1.0)
    axes[1].set_xlabel("% Change in Test RMSE (V2 − V1; negative = V2 improved)")
    axes[1].set_title("Regression Ablation: Impact of Adding `regime`")
    for i, v in enumerate(reg_abl["rel_pct"]):
        axes[1].text(v, i, f" {v:+.2f}%", va="center", fontsize=8)

    fig.suptitle("Atmospheric Regime Ablation Study: Physical Features Only vs. + Categorical Regime", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("18_regime_ablation.png")

    return {"ablation": ablation_rows}


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    print("=" * 78)
    print("FSO ADAPTIVE EQUALIZER ML PIPELINE — FULL EXECUTION")
    print(f"Project dir: {PROJECT_DIR}")
    print(f"XGBoost available: {HAS_XGB} | SHAP available: {HAS_SHAP}")
    print("=" * 78)

    df, p1_info = phase1_inspect_and_clean()
    p2_info = phase2_eda(df)
    p3_summary, clf_artifacts = phase3_classification(df)
    p4_best, preds_te, _ = phase4_regression(df)
    p5_info = phase5_selection(df, clf_artifacts, preds_te)
    p6_info = phase6_feature_importance(df)
    p7_info = phase7_regime_ablation(df, p3_summary, p4_best)

    total_time = time.perf_counter() - t_start
    master_summary = {
        "runtime_seconds": round(total_time, 2),
        "has_xgboost": HAS_XGB,
        "has_shap": HAS_SHAP,
        "phase1": p1_info,
        "phase2_collinear_count": len(p2_info["collinear_pairs"]),
        "phase2_collinear_pairs": p2_info["collinear_pairs"],
        "phase3_classification": p3_summary,
        "phase4_regression_best": p4_best,
        "phase5_selection": p5_info,
        "phase6_feature_importance_top5": p6_info["top5_label_perm"],
        "phase6_shap_available": p6_info["shap_available"],
        "phase7_regime_ablation": p7_info["ablation"],
    }
    with open(RESULTS_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    print("\n" + "=" * 78)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {total_time:.1f}s")
    print(f"Summary JSON: {RESULTS_DIR / 'summary_metrics.json'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
