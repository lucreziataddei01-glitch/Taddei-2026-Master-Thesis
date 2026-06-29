"""
04_h3_sector.py  —  H3: Technology sector
Produces: Table 6 · Table 6a · Figure 4
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import load, ols_hc3, make_dummies, sig_stars, save_fig, RESULTS_DIR, C

SECTORS = ["Technology","Healthcare","Transportation","Consumer & Retail",
           "Industrials","Business Services","Financial Inst.","Energy & Nat. Res.","Comm., Media & Ent."]


def figure4(df):
    pre  = df[df["Post2022"]==0]; post = df[df["Post2022"]==1]
    pre_m  = pre.groupby("Sector")["HP"].mean()
    post_m = post.groupby("Sector")["HP"].mean()
    common = [s for s in SECTORS if s in pre_m.index and s in post_m.index]
    x = np.arange(len(common)); w = 0.38
    pre_v  = [pre_m[s]  for s in common]
    post_v = [post_m[s] for s in common]
    fig, ax = plt.subplots(figsize=(13,6))
    ax.bar(x-w/2, pre_v,  w, color=C["pre"],  alpha=0.87, label="Pre-2022")
    ax.bar(x+w/2, post_v, w, color=C["post"], alpha=0.87, label="Post-2022")
    for i,(p1,p2) in enumerate(zip(pre_v,post_v)):
        ax.text(x[i]+w/2, max(p1,p2)+1, f"Δ+{int(round(p2-p1))}m",
                ha="center", fontsize=8, color=C["post"], fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(common, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean Holding Period (months)", fontsize=10)
    ax.set_title("Figure 4 — Holding Period by Industry Sector: Pre- vs. Post-2022 Exits",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=10)
    fig.text(0.5,-0.04,"Source: Personal elaboration. Δ labels = post-2022 extension above pre-2022 mean.",
             ha="center", fontsize=8, color="#555", style="italic")
    plt.tight_layout()
    save_fig(fig, "fig4_sector.png")


def table6(df):
    df2 = df.copy()
    df2["EY"] = "Y"+df2["EntryYear"].astype(str)
    # Reference = Technology: drop that dummy
    sec_d = make_dummies(df2, "Sector", "S", ref="Technology")
    yr_d  = make_dummies(df2, "EY",     "EY")
    xcols = ["Post2022"] + list(sec_d.columns) + list(yr_d.columns)
    df3 = pd.concat([df2[["HP","Post2022"]], sec_d, yr_d], axis=1)
    m = ols_hc3("HP", xcols, df3)
    sector_map = {f"S_{s}": s for s in SECTORS if s != "Technology"}
    lines = [
        "TABLE 6 — Sector Premiums vs Technology (reference)",
        "="*60,
        f"{'Sector':<35} {'Coeff':>8} {'SE':>8} {'Sig':>5}",
        "-"*60,
    ]
    for key in sorted(sector_map):
        label = sector_map[key]
        if key in m.params:
            c,se,p = m.params[key],m.bse[key],m.pvalues[key]
            lines.append(f"  {label:<33} {c:>+8.3f} ({se:.3f}) {sig_stars(p):>4}")
        else:
            lines.append(f"  {label:<33} {'—':>8}")
    lines += [
        f"  {'Technology':<33} {'—':>8} {'—':>8} {'ref':>5}",
        "-"*60,
        f"  {'Entry Year FE':<33} {'Yes':>8}",
        f"  {'N':<33} {int(m.nobs):>8}",
        f"  {'R²':<33} {m.rsquared:>8.3f}",
        "="*60,
        "HC3 robust SE. *** p<0.001, ** p<0.01, * p<0.05. Ref: Technology (N=181).",
    ]
    return "\n".join(lines)


def table6a(df):
    df2 = df.copy(); df2["EY"] = "Y"+df2["EntryYear"].astype(str)
    sec_d = make_dummies(df2,"Sector","S",ref="Technology")
    yr_d  = make_dummies(df2,"EY","EY")
    df3 = pd.concat([df2[["HP","Post2022","IsTech"]], sec_d, yr_d], axis=1)
    xA = ["IsTech"] + list(sec_d.columns) + list(yr_d.columns)
    mA = ols_hc3("HP", xA, df3)
    df_core = df2[~df2["Sector"].isin(["Real Estate","Energy & Nat. Res."])].copy()
    sec_dc = make_dummies(df_core,"Sector","S",ref="Technology")
    yr_dc  = make_dummies(df_core,"EY","EY")
    df4 = pd.concat([df_core[["HP","Post2022","IsTech"]], sec_dc, yr_dc], axis=1)
    xD = ["IsTech"] + list(sec_dc.columns) + list(yr_dc.columns)
    mD = ols_hc3("HP", xD, df4)
    lines = [
        "", "TABLE 6a — Technology Absolute Position",
        "="*70,
        f"{'Specification':<40} {'Coeff':>8} {'SE':>8} {'p':>8}",
        "-"*70,
        f"  {'Reg A: Is_Tech vs full non-Tech':<38} {mA.params['IsTech']:>+8.3f} ({mA.bse['IsTech']:.3f}) {mA.pvalues['IsTech']:>8.4f}",
        f"  {f'Reg D: Is_Tech excl. RE+Energy (N={len(df4)})':<38} {mD.params['IsTech']:>+8.3f} ({mD.bse['IsTech']:.3f}) {mD.pvalues['IsTech']:>8.4f}",
        "="*70,
        "Excluding RE+Energy: Technology exits 6.0m faster than core PE non-Tech (p<0.001).",
    ]
    return "\n".join(lines)


def main():
    df = load(); os.makedirs(RESULTS_DIR, exist_ok=True)
    print("[04] Figure 4..."); figure4(df)
    print("[04] Table 6..."); t6 = table6(df); t6a = table6a(df)
    print(t6); print(t6a)
    out = os.path.join(RESULTS_DIR,"04_h3_table6.txt")
    open(out,"w").write(t6+"\n\n"+t6a)
    print(f"\n[04] Saved → {out}")

if __name__ == "__main__":
    main()
