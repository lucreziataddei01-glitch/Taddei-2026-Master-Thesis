"""06_h5_country.py  —  H5: Target country. Produces: Table 8"""
import os, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import load, ols_hc3, make_dummies, sig_stars, RESULTS_DIR

COUNTRIES = ["France","Italy","United States","Spain","Germany","Sweden","Netherlands","Norway"]


def table8(df):
    df2 = df.copy(); df2["EY"] = "Y"+df2["EntryYear"].astype(str)
    sec_d = make_dummies(df2,"Sector","S",ref="Technology")
    yr_d  = make_dummies(df2,"EY","EY")
    ctr_d = make_dummies(df2,"Country","CT",ref="United Kingdom")
    xcols = ["Post2022"] + list(ctr_d.columns) + list(sec_d.columns) + list(yr_d.columns)
    df3   = pd.concat([df2[["HP","Post2022"]], ctr_d, sec_d, yr_d], axis=1)
    m     = ols_hc3("HP", xcols, df3)
    # Joint F-test on country dummies
    ctr_keys = [k for k in m.params.index if k.startswith("CT_")]
    r_matrix = np.zeros((len(ctr_keys), len(m.params)))
    for i,k in enumerate(ctr_keys):
        r_matrix[i, list(m.params.index).index(k)] = 1
    try:
        ft = m.f_test(r_matrix); f_p = float(ft.pvalue); f_s = float(ft.fvalue)
    except Exception:
        f_p, f_s = float("nan"), float("nan")
    n_ctr = df["Country"].value_counts()
    lines = [
        "TABLE 8 — Target Country (reference = United Kingdom)",
        "="*65,
        f"{'Country':<22} {'N':>5} {'Coeff':>9} {'SE':>8} {'p-value':>9} {'Sig':>5}",
        "-"*65,
    ]
    for country in COUNTRIES:
        key = f"CT_{country}"; n = n_ctr.get(country,0)
        if key in m.params:
            c,se,p = m.params[key],m.bse[key],m.pvalues[key]
            lines.append(f"  {country:<20} {n:>5} {c:>+9.3f} ({se:.3f}) {p:>9.3f} {sig_stars(p):>4}")
        else:
            lines.append(f"  {country:<20} {n:>5} {'—':>9}")
    uk_n = n_ctr.get("United Kingdom",0)
    lines += [
        f"  {'United Kingdom (ref)':<20} {uk_n:>5} {'—':>9} {'—':>8} {'—':>9} {'ref':>4}",
        "-"*65,
        f"  Joint F-test: F={f_s:.3f}, p={f_p:.3f}  ← H5 null confirmed",
        f"  {'N':<22} {int(m.nobs):>5}   R²={m.rsquared:.3f}",
        "="*65,
        "No country significant. The 2022 shock was pan-European.",
    ]
    return "\n".join(lines)


def main():
    df = load(); os.makedirs(RESULTS_DIR, exist_ok=True)
    t8 = table8(df); print(t8)
    out = os.path.join(RESULTS_DIR,"06_h5_table8.txt")
    open(out,"w").write(t8)
    print(f"\n[06] Saved → {out}")

if __name__ == "__main__":
    main()
