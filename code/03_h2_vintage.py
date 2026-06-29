"""
03_h2_vintage.py  —  H2: Vintage cohort effect
Produces: Table 5 · Figure 3
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import load, ols_hc3, make_dummies, sig_stars, save_fig, RESULTS_DIR, C


def figure3(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    hp_entry = df.groupby("EntryYear")["HP"].agg(["mean","count"]).reset_index()
    colors_l = [C["post"] if y>=2019 else C["pre"] for y in hp_entry["EntryYear"]]
    ax1.bar(hp_entry["EntryYear"], hp_entry["mean"], color=colors_l, alpha=0.87, width=0.72, zorder=2)
    ax1.axvline(2018.5, color="black", linestyle="--", lw=1.3, alpha=0.7)
    ax1.text(2018.7, hp_entry["mean"].max()*0.97, "Peak\nvintage →", fontsize=8.5, va="top")
    ax1.set_xlabel("Entry Year (Vintage)", fontsize=10); ax1.set_ylabel("Mean Holding Period (months)", fontsize=10)
    ax1.set_title("Mean HP by Entry Vintage\n(Full Sample)", fontsize=11, fontweight="bold")
    ax1.set_xticks(hp_entry["EntryYear"])
    ax1.set_xticklabels(hp_entry["EntryYear"].astype(int), rotation=45, ha="right")
    ax1.legend(handles=[mpatches.Patch(color=C["pre"],alpha=0.87,label="Pre-Peak Vintage"),
                        mpatches.Patch(color=C["post"],alpha=0.87,label="Peak Vintage (2019–22)")], fontsize=8.5)
    post_df = df[df["Post2022"]==1]
    hp_post = post_df.groupby("EntryYear")["HP"].agg(["mean","count"]).reset_index()
    hp_post = hp_post[hp_post["count"]>=3]
    colors_r = [C["post"] if y>=2019 else C["pre"] for y in hp_post["EntryYear"]]
    ax2.bar(hp_post["EntryYear"], hp_post["mean"], color=colors_r, alpha=0.87, width=0.72, zorder=2)
    ax2.axvline(2018.5, color="black", linestyle="--", lw=1.3, alpha=0.7)
    for _, row in hp_post.iterrows():
        ax2.text(row["EntryYear"], row["mean"]+1.5,
                 f"{int(round(row['mean']))}m\n(N={int(row['count'])})", ha="center", fontsize=7.5)
    ax2.set_xlabel("Entry Year (Vintage)", fontsize=10); ax2.set_ylabel("Mean Holding Period (months)", fontsize=10)
    ax2.set_title("Mean HP by Vintage\n(Post-2022 Exits Only, N=243)", fontsize=11, fontweight="bold")
    ax2.set_xticks(hp_post["EntryYear"])
    ax2.set_xticklabels(hp_post["EntryYear"].astype(int), rotation=45, ha="right")
    ax2.legend(handles=[mpatches.Patch(color=C["pre"],alpha=0.87,label="Pre-Peak (trapped)"),
                        mpatches.Patch(color=C["post"],alpha=0.87,label="Peak Vintage (fast exits)")], fontsize=8.5)
    fig.suptitle("Figure 3 — Vintage Year and Holding Period Dynamics", fontsize=12, fontweight="bold", y=1.01)
    fig.text(0.5,-0.03,
             "Source: Personal elaboration on Mergermarket data. Left: full sample. "
             "Right: post-2022 exits only (N=243), showing inverted 'trapped' dynamic for older vintages.",
             ha="center", fontsize=8, color="#555", style="italic")
    plt.tight_layout()
    save_fig(fig, "fig3_vintage_dynamics.png")


def table5(df):
    sec_d = make_dummies(df, "Sector", "S")
    xcols_base = ["Post2022","VintagePeak"] + list(sec_d.columns)
    df3 = pd.concat([df[["HP","Post2022","VintagePeak","Post2022_x_VintagePeak"]], sec_d], axis=1)
    m3 = ols_hc3("HP", xcols_base, df3)
    xcols_int  = ["Post2022","VintagePeak","Post2022_x_VintagePeak"] + list(sec_d.columns)
    m4 = ols_hc3("HP", xcols_int,  df3)
    post = df[df["Post2022"]==1]
    pk  = post[post["VintagePeak"]==1]["HP"]
    npk = post[post["VintagePeak"]==0]["HP"]

    def fmt(m, v):
        if v not in m.params.index: return f"{'—':>20}"
        return f"{m.params[v]:>+9.3f}{sig_stars(m.pvalues[v]):<4} ({m.bse[v]:.3f})"

    lines = [
        "TABLE 5 — Regression: Post-2022 and Vintage Year",
        "="*70,
        f"{'Variable':<30} {'Reg 3':>18} {'Reg 4 (interaction)':>22}",
        "-"*70,
        f"  {'Post-2022':<28} {fmt(m3,'Post2022'):>18}  {fmt(m4,'Post2022'):>22}",
        f"  {'Vintage Peak (2019–2022)':<28} {fmt(m3,'VintagePeak'):>18}  {fmt(m4,'VintagePeak'):>22}",
        f"  {'Post-2022 × Vintage Peak':<28} {'—':>18}  {fmt(m4,'Post2022_x_VintagePeak'):>22}",
        "-"*70,
        f"  {'Sector FE':<28} {'Yes':>18}  {'Yes':>22}",
        f"  {'N':<28} {int(m3.nobs):>18}  {int(m4.nobs):>22}",
        f"  {'R²':<28} {m3.rsquared:>18.3f}  {m4.rsquared:>22.3f}",
        "="*70,
        "*** p<0.001.  HC3 robust SE in parentheses. Year FE excluded (collinear with Vintage Peak).",
        "",
        "SUB-SAMPLE: Post-2022 exits only (N=243)",
        f"  Peak vintage   (N={len(pk)}): mean HP = {pk.mean():.2f}m",
        f"  Non-peak       (N={len(npk)}): mean HP = {npk.mean():.2f}m",
        f"  Δ = {npk.mean()-pk.mean():+.2f}m  ← 'Trapped at the Top' dynamic",
    ]
    return "\n".join(lines)


def main():
    df = load(); os.makedirs(RESULTS_DIR, exist_ok=True)
    print("[03] Figure 3..."); figure3(df)
    print("[03] Table 5..."); t5 = table5(df); print(t5)
    out = os.path.join(RESULTS_DIR,"03_h2_table5.txt")
    open(out,"w").write(t5)
    print(f"\n[03] Saved → {out}")

if __name__ == "__main__":
    main()
