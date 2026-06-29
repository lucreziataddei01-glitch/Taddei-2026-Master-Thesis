"""
02_h1_post2022.py  —  H1: Post-2022 structural break
Produces: Table 4 · Figure 1 · Figure 2
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import load, ols_hc3, make_dummies, sig_stars, save_fig, RESULTS_DIR, C


def figure1(df):
    hp_yr = (df.assign(year=df["Exit Date"].dt.year)
               .groupby("year")["HP"].agg(["mean","median","count"]).reset_index())
    fig, ax = plt.subplots(figsize=(11,5.5))
    colors = [C["post"] if y > 2022 else C["pre"] for y in hp_yr["year"]]
    ax.bar(hp_yr["year"], hp_yr["mean"], color=colors, alpha=0.87, width=0.72, zorder=2)
    ax.plot(hp_yr["year"], hp_yr["median"], "o--", color=C["median"], lw=1.8, ms=6, label="Median HP", zorder=3)
    for _, row in hp_yr.iterrows():
        ax.text(row["year"], row["mean"]+0.8, f"{int(round(row['mean']))}m",
                ha="center", fontsize=8.5, fontweight="bold")
    ax.axvline(2022.5, color=C["post"], linestyle="--", lw=1.5, alpha=0.8)
    ax.text(2022.6, ax.get_ylim()[1]*0.96, "Dec 2022\nInflection", fontsize=8.5, color=C["post"], va="top")
    ax.set_xlabel("Exit Year", fontsize=11); ax.set_ylabel("Holding Period (months)", fontsize=11)
    ax.set_title("Figure 1 — Mean and Median Holding Period by Exit Year (2014–2026)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(hp_yr["year"])
    ax.set_xticklabels(hp_yr["year"].astype(int), rotation=45, ha="right")
    pre_p  = mpatches.Patch(color=C["pre"],  alpha=0.87, label="Pre-2022 exits")
    post_p = mpatches.Patch(color=C["post"], alpha=0.87, label="Post-2022 exits")
    med_l  = plt.Line2D([0],[0], color=C["median"], marker="o", linestyle="--", lw=1.8, ms=6, label="Median HP")
    ax.legend(handles=[pre_p, post_p, med_l], fontsize=9, loc="upper left")
    fig.text(0.5,-0.02,"Source: Author's elaboration on Mergermarket data, N=863. Red bars = post-2022 exits.",
             ha="center", fontsize=8, color="#555", style="italic")
    plt.tight_layout()
    save_fig(fig, "fig1_hp_by_exit_year.png")


def figure2(df):
    pre  = df[df["Post2022"]==0]["HP"]
    post = df[df["Post2022"]==1]["HP"]
    fig = plt.figure(figsize=(12,5))
    gs  = gridspec.GridSpec(1,2,figure=fig,wspace=0.35)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
    ax1.hist(pre,  bins=28, alpha=0.62, color=C["pre"],  density=True, label=f"Pre-2022  (N={len(pre)}, mean={pre.mean():.1f}m)")
    ax1.hist(post, bins=22, alpha=0.62, color=C["post"], density=True, label=f"Post-2022 (N={len(post)}, mean={post.mean():.1f}m)")
    ax1.axvline(pre.mean(),  color=C["pre"],  linestyle="--", lw=1.5)
    ax1.axvline(post.mean(), color=C["post"], linestyle="--", lw=1.5)
    ax1.set_xlabel("Holding Period (months)", fontsize=10); ax1.set_ylabel("Density", fontsize=10)
    ax1.set_title("Distribution of Holding Periods", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    bp = ax2.boxplot([pre, post], labels=["Pre-2022\n(N=620)","Post-2022\n(N=243)"],
                     patch_artist=True,
                     boxprops=dict(facecolor="white"), medianprops=dict(color="black",lw=2))
    for patch, col in zip(bp["boxes"], [C["pre"], C["post"]]):
        patch.set_facecolor(col); patch.set_alpha(0.5)
    for i, (data, xpos) in enumerate([(pre,1),(post,2)]):
        ax2.text(xpos+0.28, data.mean(), f"Mean: {data.mean():.1f}m", fontsize=8, va="center")
        ax2.text(xpos+0.28, data.median()-5, f"Md: {data.median():.1f}m", fontsize=8, va="center", color="#555")
    ax2.set_ylabel("Holding Period (months)", fontsize=10)
    ax2.set_title("Pre vs. Post-2022 Comparison", fontsize=11, fontweight="bold")
    fig.suptitle("Figure 2 — Distribution of Holding Periods: Pre- vs Post-2022 Exits",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.text(0.5,-0.03,"Source: Author's elaboration on Mergermarket data, N=863.",
             ha="center", fontsize=8, color="#555", style="italic")
    plt.tight_layout()
    save_fig(fig, "fig2_distribution.png")


def table4(df):
    df2 = df.copy()
    df2["EY"] = "Y" + df2["EntryYear"].astype(str)
    sec_d = make_dummies(df2, "Sector", "Sec")
    yr_d  = make_dummies(df2, "EY",     "EY")
    # Reg 1: bivariate
    m1 = ols_hc3("HP", ["Post2022"], df2)
    # Reg 2: + year FE + sector FE
    xcols2 = ["Post2022"] + list(sec_d.columns) + list(yr_d.columns)
    df3 = pd.concat([df2[["HP","Post2022"]], sec_d, yr_d], axis=1)
    m2 = ols_hc3("HP", xcols2, df3)
    ic = m1.params.get("const", m1.params.get("Intercept", 0))
    icp = m1.pvalues.get("const", m1.pvalues.get("Intercept", 1))
    ics = m1.bse.get("const", m1.bse.get("Intercept", 0))
    lines = [
        "TABLE 4 — Regression of Holding Period and Post-2022",
        "="*62,
        f"{'Variable':<26} {'Reg 1 (bivariate)':>18} {'Reg 2 (+YR+Sec FE)':>18}",
        "-"*62,
        f"  {'Post-2022':<24} {m1.params['Post2022']:>+8.3f}{sig_stars(m1.pvalues['Post2022']):<4}({m1.bse['Post2022']:.3f})"
        f"  {m2.params['Post2022']:>+8.3f}{sig_stars(m2.pvalues['Post2022']):<4}({m2.bse['Post2022']:.3f})",
        f"  {'Constant':<24} {ic:>+8.3f}{sig_stars(icp):<4}({ics:.3f}){'—':>22}",
        "-"*62,
        f"  {'Entry Year FE':<24} {'No':>18}  {'Yes':>18}",
        f"  {'Sector FE':<24} {'No':>18}  {'Yes':>18}",
        f"  {'N':<24} {int(m1.nobs):>18}  {int(m2.nobs):>18}",
        f"  {'R²':<24} {m1.rsquared:>18.3f}  {m2.rsquared:>18.3f}",
        f"  {'Adj. R²':<24} {'—':>18}  {m2.rsquared_adj:>18.3f}",
        "="*62,
        "*** p<0.001, ** p<0.01, * p<0.05.  HC3 robust SE in parentheses.",
    ]
    return "\n".join(lines)


def main():
    df = load(); os.makedirs(RESULTS_DIR, exist_ok=True)
    print("[02] Figure 1..."); figure1(df)
    print("[02] Figure 2..."); figure2(df)
    print("[02] Table 4..."); t4 = table4(df); print(t4)
    out = os.path.join(RESULTS_DIR,"02_h1_table4.txt")
    open(out,"w").write(t4)
    print(f"\n[02] Saved → {out}")

if __name__ == "__main__":
    main()
