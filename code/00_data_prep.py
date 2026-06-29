"""
00_data_prep.py
---------------
Data loading, cleaning and variable construction.
Reads Dataset_Enriched.xlsx and produces a clean DataFrame used by all
subsequent scripts.  Run this script first — it also prints a quick
sanity-check to stdout so you can verify the numbers match the thesis.

Usage:
    python 00_data_prep.py

Output:
    Prints dataset summary to stdout.
    The load_data() function is imported by all other scripts.
"""

import os
import pandas as pd
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA    = os.path.join(ROOT, "data", "Dataset_Enriched.xlsx")
FIGURES = os.path.join(ROOT, "figures")
RESULTS = os.path.join(ROOT, "results")


def load_data(path: str = DATA) -> pd.DataFrame:
    """
    Load Dataset_Enriched.xlsx and return a clean, analysis-ready DataFrame.

    Key variables constructed / renamed:
        HP            – holding period in months  (from 'Holding Period (months)')
        Post2022      – 1 if exit date > 31 Dec 2022
        VintagePeak   – 1 if entry year 2019-2022
        SizeCat       – size category string  ('Small', 'Mid', 'Large', 'MegaCap')
        Sector        – target sector string
        Country       – target country string
        EntryYear     – integer entry year
        ExitYear      – integer exit year
        ECB_rate_exit – ECB deposit facility rate at exit date (%)
        lnDealSize    – natural log of deal size in €m
    """
    df = pd.read_excel(path)

    # ── Date columns ──────────────────────────────────────────────────────────
    df["Entry Date"] = pd.to_datetime(df["Entry Date"])
    df["Exit Date"]  = pd.to_datetime(df["Exit Date"])

    # ── Rename for convenience ────────────────────────────────────────────────
    df = df.rename(columns={
        "Holding Period (months)": "HP",
        "Post-2022":               "Post2022",
        "Vintage Peak":            "VintagePeak",
        "Target Sector":           "Sector",
        "Target Country":          "Country",
        "Entry Year":              "EntryYear",
        "Exit Year":               "ExitYear",
        "Size Category":           "SizeCat",
        "ln(Deal Size)":           "lnDealSize",
        "Deal Size (€m)":          "DealSize",
        "Entry EV/EBITDA":         "EntryMultiple",
        "ECB_rate_exit":           "ECB_rate_exit",
        "ECB_rate_entry":          "ECB_rate_entry",
        "ECB_rate_change":         "ECB_rate_change",
        "EPL_index":               "EPL",
        "legal_origin":            "LegalOrigin",
        "doing_business":          "DoingBusiness",
    })

    # ── Sector clean labels ───────────────────────────────────────────────────
    sector_map = {
        "Communications, Media & Entertainment": "Comm., Media & Ent.",
        "Energy & Natural Resources":            "Energy & Nat. Res.",
        "Financial Institutions":                "Financial Inst.",
    }
    df["Sector"] = df["Sector"].replace(sector_map)

    # ── Size category ordering ────────────────────────────────────────────────
    size_order = ["Small (<€55m)", "Mid (€55-247m)", "Large (€247m-1bn)", "MegaCap (>€1bn)"]
    # normalise any minor formatting differences in the xlsx
    df["SizeCat"] = df["SizeCat"].str.replace("€247m–1bn", "€247m-1bn") \
                                  .str.replace("€247m-€1bn", "€247m-1bn") \
                                  .str.replace(">€1bn",      ">€1bn")
    df["SizeCat"] = pd.Categorical(df["SizeCat"], categories=size_order, ordered=True)

    # ── Boolean convenience columns ───────────────────────────────────────────
    df["IsTech"]    = (df["Sector"] == "Technology").astype(int)
    df["IsFrance"]  = (df["Country"] == "France").astype(int)
    df["IsUK"]      = (df["Country"] == "United Kingdom").astype(int)
    df["IsMegaCap"] = (df["MegaCap"]).astype(int)

    # ── Interaction term used in H2 ───────────────────────────────────────────
    df["Post2022_x_VintagePeak"] = df["Post2022"] * df["VintagePeak"]

    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print the key descriptive numbers from Table 2 of the thesis."""
    print("=" * 60)
    print("DATASET SUMMARY — Taddei (2026)")
    print("=" * 60)
    print(f"  N observations       : {len(df):,}")
    print(f"  Entry years          : {df['EntryYear'].min()}–{df['EntryYear'].max()}")
    print(f"  Exit years           : {df['ExitYear'].min()}–{df['ExitYear'].max()}")
    print()
    print(f"  Mean HP (months)     : {df['HP'].mean():.2f}")
    print(f"  Median HP (months)   : {df['HP'].median():.2f}")
    print(f"  Std Dev HP           : {df['HP'].std():.2f}")
    print(f"  Min / Max HP         : {df['HP'].min():.1f} / {df['HP'].max():.1f}")
    print()
    print(f"  Post-2022 exits      : {df['Post2022'].sum():,}  "
          f"({df['Post2022'].mean()*100:.1f}%)")
    print(f"  Vintage Peak 2019-22 : {df['VintagePeak'].sum():,}  "
          f"({df['VintagePeak'].mean()*100:.1f}%)")
    print(f"  MegaCap (>€1bn)      : {df['IsMegaCap'].sum():,}  "
          f"({df['IsMegaCap'].mean()*100:.1f}%)")
    print()
    print("  Sector distribution:")
    sec = df.groupby("Sector")["HP"].agg(["count", "mean"]).sort_values("count", ascending=False)
    for sector, row in sec.iterrows():
        print(f"    {sector:<35} N={int(row['count']):>3}  mean={row['mean']:.1f}m")
    print()
    print("  Size distribution:")
    sz = df.groupby("SizeCat", observed=True)["HP"].agg(["count", "mean"])
    for cat, row in sz.iterrows():
        print(f"    {str(cat):<22} N={int(row['count']):>3}  mean={row['mean']:.1f}m")
    print("=" * 60)


if __name__ == "__main__":
    df = load_data()
    print_summary(df)
