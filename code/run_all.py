"""
run_all.py
----------
Master script — runs all analysis scripts in order and reports success/failure.

Usage:
    python run_all.py

Output:
    All figures saved to ../figures/
    All regression tables saved to ../results/
"""

import subprocess
import sys
import os
import time

SCRIPTS = [
    ("00_data_prep.py",         "Data preparation & sanity check"),
    ("01_descriptive_stats.py", "Descriptive statistics (Tables 2a–2d, 3)"),
    ("02_h1_post2022.py",       "H1: Post-2022 structural break (Table 4, Figs 1–2)"),
    ("03_h2_vintage.py",        "H2: Vintage cohort effect (Table 5, Fig 3)"),
    ("04_h3_sector.py",         "H3: Technology sector (Table 6, Fig 4)"),
    ("05_h4_dealsize.py",       "H4: MegaCap deal dynamics (Table 7)"),
    ("06_h5_country.py",        "H5: Target country (Table 8)"),
    ("07_full_regression.py",   "Full multiple regression (Table 9)"),
    ("08_robustness.py",        "Robustness checks (Tables 10–11, Figs 5–7)"),
]

CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    print("=" * 65)
    print("REPLICATION PACKAGE — Taddei (2026)")
    print("Trapped at the Top: Why European PE Funds Are Holding")
    print("Longer After 2022")
    print("=" * 65)
    print()

    results = []
    total_start = time.time()

    for script, description in SCRIPTS:
        path = os.path.join(CODE_DIR, script)
        print(f"▶  {description}")
        print(f"   Running {script}...")
        start = time.time()
        result = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True
        )
        elapsed = time.time() - start
        if result.returncode == 0:
            print(f"   ✓  Done in {elapsed:.1f}s")
            results.append((script, True, None))
        else:
            print(f"   ✗  FAILED ({elapsed:.1f}s)")
            print(f"      {result.stderr.strip()[-300:]}")
            results.append((script, False, result.stderr.strip()[-200:]))
        print()

    total_elapsed = time.time() - total_start
    print("=" * 65)
    print(f"SUMMARY  ({total_elapsed:.1f}s total)")
    print("=" * 65)
    ok  = sum(1 for _, s, _ in results if s)
    bad = sum(1 for _, s, _ in results if not s)
    print(f"  ✓  {ok} scripts completed successfully")
    if bad:
        print(f"  ✗  {bad} scripts failed:")
        for script, success, err in results:
            if not success:
                print(f"      - {script}: {err}")
    print()
    print(f"  Figures → {os.path.join(os.path.dirname(CODE_DIR), 'figures')}/")
    print(f"  Results → {os.path.join(os.path.dirname(CODE_DIR), 'results')}/")


if __name__ == "__main__":
    main()
