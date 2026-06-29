"""
_utils.py
---------
Shared helpers: data loader, OLS with HC3 SE (manual dummies), paths.
Imported by all analysis scripts — do not run directly.
"""

import os, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(ROOT, "data", "Dataset_Enriched.xlsx")
FIGURES_DIR = os.path.join(ROOT, "figures")
RESULTS_DIR = os.path.join(ROOT, "results")

# ── Colour palette ────────────────────────────────────────────────────────────
C = {
    "pre":  "#2E6DA4",
    "post": "#C0392B",
    "median":"#5D8AAB",
    "peak": "#E8A020",
    "gray": "#95A5A6",
}

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
})


def load(path=DATA_PATH):
    """Load and return the clean analysis-ready DataFrame."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib, importlib.util
    spec = importlib.util.spec_from_file_location(
        "data_prep",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_data_prep.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_data(path)


def ols_hc3(y_col, x_cols, df, add_const=True):
    """
    Fit OLS with HC3 robust SE using manual design matrix (no patsy).

    Parameters
    ----------
    y_col  : str         — name of dependent variable column
    x_cols : list[str]   — names of regressor columns (already numeric/dummy)
    df     : DataFrame   — analysis data (rows with NaN in y_col or x_cols dropped)
    add_const : bool     — add intercept (default True)

    Returns statsmodels RegressionResultsWrapper.
    """
    sub = df[[y_col] + x_cols].dropna()
    X = sub[x_cols].astype(float)
    if add_const:
        X = sm.add_constant(X, has_constant="add")
    y = sub[y_col].astype(float)
    return sm.OLS(y, X).fit(cov_type="HC3")


def make_dummies(df, col, prefix, drop_first=True, ref=None):
    """
    Return dummy DataFrame for categorical column col.
    If ref is given, that level is dropped (reference category).
    Otherwise drop_first=True drops the first alphabetical level.
    """
    dummies = pd.get_dummies(df[col], prefix=prefix)
    if ref is not None:
        col_to_drop = f"{prefix}_{ref}" if f"{prefix}_{ref}" in dummies.columns else None
        if col_to_drop:
            dummies = dummies.drop(columns=[col_to_drop])
    elif drop_first:
        dummies = dummies.iloc[:, 1:]
    return dummies.astype(int)


def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "†"
    return "n.s."


def fmt_coef(coef, pval, se=None):
    s = f"{coef:+.3f}{sig_stars(pval)}"
    if se is not None:
        s += f"\n({se:.3f})"
    return s


def save_fig(fig, name, dpi=180):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  → Saved {path}")
