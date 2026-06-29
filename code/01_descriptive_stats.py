"""
01_descriptive_stats.py
-----------------------
Produces all descriptive statistics reported in Chapter 3.4 of the thesis:
  - Table 2   : overall descriptive statistics
  - Table 2a  : pre- vs post-2022 sub-samples (Welch t-test)
  - Table 2b  : sector distribution + mean HP
  - Table 2c  : deal size distribution + mean HP
  - Table 2d  : entry year distribution
  - Table 3   : correlation matrix

Usage:
    python 01_descriptive_stats.py

Output:
    results/descriptive_stats.txt
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import load, RESULTS_DIR


def table2(df):
    lines = []
    lines.append("TABLE 2 — Descriptive Statistics  (N=863)")
    lines.append("-" * 70)
    lines.append(f"{'Variable':<35} {'N':>5} {'Mean':>8} {'SD':>8} {'Min':>8} {'Median':>8} {'Max':>8}")
    lines.append("-" * 70)
    rows = [
        ("Holding Period (months)",      df["HP"]),
        ("Post-2022 (dummy)",            df["Post2022"]),
        ("Vintage Peak 2019–22 (dummy)", df["VintagePeak"]),
        ("ln(Deal Size)",                df["lnDealSize"]),
        ("MegaCap (dummy)",              df["IsMegaCap"]),
        ("France (dummy)",               df["IsFrance"]),
        ("UK (dummy)",                   df["IsUK"]),
    ]
    for name, s in rows:
        s = s.dropna()
        lines.append(
            f"{name:<35} {len(s):>5} {s.mean():>8.3f} {s.std():>8.3f} "
            f"{s.min():>8.3f} {s.median():>8.3f} {s.max():>8.3f}"
        )
    lines.append("-" * 70)

    # Entry EV/EBITDA separately (N=147)
    ev = df["EntryMultiple"].dropna()
    lines.append(
        f"{'Entry EV/EBITDA  (N=147 only)':<35} {len(ev):>5} {ev.mean():>8.2f} "
        f"{ev.std():>8.2f} {ev.min():>8.2f} {ev.median():>8.2f} {ev.max():>8.2f}"
    )
    return "\n".join(lines)


def table2a(df):
    pre  = df[df["Post2022"] == 0]["HP"]
    post = df[df["Post2022"] == 1]["HP"]
    t, p = stats.ttest_ind(post, pre, equal_var=False)
    lines = [
        "",
        "TABLE 2a — Holding Period by Sub-Sample: Pre- vs Post-2022",
        "-" * 70,
        f"{'Sub-Sample':<35} {'N':>5} {'Mean HP':>9} {'Median HP':>10} {'SD':>8}",
        "-" * 70,
        f"{'Pre-2022 exits (≤ Dec 2022)':<35} {len(pre):>5} {pre.mean():>9.2f} {pre.median():>10.2f} {pre.std():>8.2f}",
        f"{'Post-2022 exits (> Dec 2022)':<35} {len(post):>5} {post.mean():>9.2f} {post.median():>10.2f} {post.std():>8.2f}",
        "-" * 70,
        f"{'Difference':<35} {'':>5} {post.mean()-pre.mean():>+9.2f} {post.median()-pre.median():>+10.2f}",
        f"  Welch t-statistic: {t:.3f}   p-value: {p:.4f}  {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'}",
    ]
    return "\n".join(lines)


def table2b(df):
    sec = df.groupby("Sector")["HP"].agg(["count", "mean"]).sort_values("count", ascending=False)
    sec["share"] = sec["count"] / sec["count"].sum() * 100
    lines = [
        "",
        "TABLE 2b — Sample Distribution by Sector",
        "-" * 55,
        f"{'Sector':<38} {'N':>5} {'Share':>7} {'Mean HP':>9}",
        "-" * 55,
    ]
    for sector, row in sec.iterrows():
        lines.append(f"{sector:<38} {int(row['count']):>5} {row['share']:>6.1f}% {row['mean']:>9.2f}")
    lines.append("-" * 55)
    lines.append("Technology is the reference category in H3 regressions.")
    return "\n".join(lines)


def table2c(df):
    sz = df.groupby("SizeCat", observed=True)["HP"].agg(["count", "mean"])
    sz["share"] = sz["count"] / sz["count"].sum() * 100
    ev_ranges = {
        "Small (<€55m)":    "<55",
        "Mid (€55-247m)":   "55–247",
        "Large (€247m-1bn)":"247–1,000",
        "MegaCap (>€1bn)":  ">1,000",
    }
    lines = [
        "",
        "TABLE 2c — Sample Distribution by Deal Size Category",
        "-" * 65,
        f"{'Size Category':<25} {'N':>5} {'Share':>7} {'Mean HP':>9} {'EV Range (€m)':>15}",
        "-" * 65,
    ]
    for cat, row in sz.iterrows():
        ev_r = ev_ranges.get(str(cat), "")
        lines.append(f"{str(cat):<25} {int(row['count']):>5} {row['share']:>6.1f}% {row['mean']:>9.2f} {ev_r:>15}")
    lines.append("-" * 65)
    lines.append("Mid (€55–247m) is the reference category in H4 regressions.")
    return "\n".join(lines)


def table2d(df):
    grp = {
        "2010–2014 (Pre-Peak)": df["EntryYear"].between(2010, 2014),
        "2015–2018 (Pre-Peak)": df["EntryYear"].between(2015, 2018),
        "2019–2022 (Peak Vintage)": df["EntryYear"].between(2019, 2022),
    }
    post = df[df["Post2022"] == 1]
    lines = [
        "",
        "TABLE 2d — Entry Year Distribution",
        "-" * 55,
        f"{'Entry Year Group':<30} {'N':>5} {'% of Post-2022 exits':>22}",
        "-" * 55,
    ]
    for label, mask in grp.items():
        n = mask.sum()
        n_post = (mask & (df["Post2022"] == 1)).sum()
        pct = n_post / len(post) * 100 if len(post) > 0 else 0
        lines.append(f"{label:<30} {n:>5} {pct:>21.0f}%")
    lines.append("-" * 55)
    return "\n".join(lines)


def table3(df):
    cols = {
        "HP":           "1. Holding Period",
        "Post2022":     "2. Post-2022",
        "VintagePeak":  "3. Vintage Peak",
        "lnDealSize":   "4. ln(Deal Size)",
        "IsTech":       "5. Technology",
    }
    sub = df[list(cols.keys())].dropna()
    corr = sub.corr()
    lines = [
        "",
        "TABLE 3 — Correlation Matrix  (N=863, Pearson)",
        "-" * 70,
        f"{'':>25}" + "".join(f"{i+1:>8}" for i in range(len(cols))),
        "-" * 70,
    ]
    for i, (col_key, col_label) in enumerate(cols.items()):
        row_str = f"{col_label:<25}"
        for j, col_key2 in enumerate(cols.keys()):
            if j > i:
                row_str += f"{'':>8}"
            else:
                r = corr.loc[col_key, col_key2]
                p_val = stats.pearsonr(sub[col_key], sub[col_key2])[1]
                star = "***" if p_val < 0.01 else "*" if p_val < 0.10 else ""
                row_str += f"{r:>5.3f}{star:<3}"
        lines.append(row_str)
    lines.append("-" * 70)
    lines.append("*** p<0.01, * p<0.10.  Pearson correlations.")
    return "\n".join(lines)


def main():
    df = load()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output = "\n".join([
        "=" * 70,
        "DESCRIPTIVE STATISTICS — Taddei (2026)",
        "Trapped at the Top: Why European PE Funds Are Holding Longer After 2022",
        "=" * 70,
        table2(df),
        table2a(df),
        table2b(df),
        table2c(df),
        table2d(df),
        table3(df),
    ])
    print(output)
    out_path = os.path.join(RESULTS_DIR, "01_descriptive_stats.txt")
    with open(out_path, "w") as f:
        f.write(output)
    print(f"\n[01] Saved → {out_path}")


if __name__ == "__main__":
    main()
