"""07_full_regression.py  —  Table 9: Full multiple regression"""
import os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import load, ols_hc3, make_dummies, sig_stars, RESULTS_DIR


def run_all(df):
    df2 = df.copy(); df2["EY"] = "Y"+df2["EntryYear"].astype(str)
    sec_d = make_dummies(df2,"Sector","S",ref="Technology")
    yr_d  = make_dummies(df2,"EY","EY")
    sz_d  = make_dummies(df2,"SizeCat".replace("SizeCat",df2.get("SizeCat",df2["SizeCat"].astype(str)).name),"SZ",ref="Mid (€55-247m)")
    df2["SC"] = df2["SizeCat"].astype(str)
    sz_d  = make_dummies(df2,"SC","SZ",ref="Mid (€55-247m)")
    base  = pd.concat([df2[["HP","Post2022","VintagePeak","Post2022_x_VintagePeak",
                              "IsFrance","ExitType_SBO","ExitType_IPO","ExitType_MBO"]],
                        sec_d, yr_d, sz_d], axis=1)

    models = {}
    models["Reg1"] = ols_hc3("HP",["Post2022"], df2)
    models["Reg2"] = ols_hc3("HP",["Post2022"]+list(yr_d.columns)+list(sec_d.columns),
                              pd.concat([df2[["HP","Post2022"]],yr_d,sec_d],axis=1))
    models["Reg3"] = ols_hc3("HP",["Post2022","VintagePeak","Post2022_x_VintagePeak"]+list(sec_d.columns),
                              pd.concat([df2[["HP","Post2022","VintagePeak","Post2022_x_VintagePeak"]],sec_d],axis=1))
    models["Reg4"] = ols_hc3("HP",["Post2022","IsFrance"]+list(sz_d.columns)+list(sec_d.columns)+list(yr_d.columns), base)
    models["Reg5"] = ols_hc3("HP",["Post2022","VintagePeak","Post2022_x_VintagePeak","IsFrance"]+list(sz_d.columns)+list(sec_d.columns), base)
    models["Reg6"] = ols_hc3("HP",["Post2022","ExitType_SBO","ExitType_IPO","ExitType_MBO"]+list(yr_d.columns)+list(sec_d.columns), base)
    return models


def print_table9(models):
    keys = ["Reg1","Reg2","Reg3","Reg4","Reg5","Reg6"]
    rows = [
        ("Post-2022",               "Post2022"),
        ("Vintage Peak",            "VintagePeak"),
        ("Post×Vintage Peak",       "Post2022_x_VintagePeak"),
        ("Healthcare",              "S_Healthcare"),
        ("Transportation",          "S_Transportation"),
        ("MegaCap (>€1bn)",         "SZ_MegaCap (>€1bn)"),
        ("Large (€247m–1bn)",       "SZ_Large (€247m-1bn)"),
        ("France",                  "IsFrance"),
        ("SBO vs Trade Sale",       "ExitType_SBO"),
        ("IPO vs Trade Sale",       "ExitType_IPO"),
        ("MBO vs Trade Sale",       "ExitType_MBO"),
    ]
    def cell(m,v):
        if v not in m.params.index: return "—"
        return f"{m.params[v]:>+.3f}{sig_stars(m.pvalues[v])}"
    W = 15
    lines = [
        "TABLE 9 — Multiple Regressions: Full Results",
        "="*(30+W*len(keys)),
        f"{'Variable':<30}"+"".join(f"{k:>{W}}" for k in keys),
        "-"*(30+W*len(keys)),
    ]
    for label,var in rows:
        lines.append(f"{label:<30}"+"".join(f"{cell(models[k],var):>{W}}" for k in keys))
    lines.append("-"*(30+W*len(keys)))
    for stat,fn in [
        ("Entry Year FE", lambda m: "Yes" if any("EY_" in p for p in m.params.index) else "No"),
        ("Sector FE",     lambda m: "Yes" if any("S_"  in p for p in m.params.index) else "No"),
        ("Exit Type FE",  lambda m: "Yes" if "ExitType_SBO" in m.params.index       else "No"),
        ("N",             lambda m: str(int(m.nobs))),
        ("R²",            lambda m: f"{m.rsquared:.3f}"),
        ("Adj. R²",       lambda m: f"{m.rsquared_adj:.3f}"),
    ]:
        lines.append(f"{stat:<30}"+"".join(f"{fn(models[k]):>{W}}" for k in keys))
    lines += ["="*(30+W*len(keys)),
              "*** p<0.001, ** p<0.01, * p<0.05. HC3 robust SE.",
              "Reg 3 excludes entry year FE (collinear with Vintage Peak)."]
    return "\n".join(lines)


def main():
    df = load(); os.makedirs(RESULTS_DIR, exist_ok=True)
    print("[07] Running Table 9 regressions...")
    models = run_all(df); table = print_table9(models); print(table)
    out = os.path.join(RESULTS_DIR,"07_full_regression_table9.txt")
    open(out,"w").write(table)
    print(f"\n[07] Saved → {out}")

if __name__ == "__main__":
    main()
