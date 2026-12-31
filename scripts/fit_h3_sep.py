"""Exploratory H3b (stated in the change log before it was run):
does the combine 90-degree break predict the separation a DB allows after
his flips in regular-season games?

Flip-level mixed model, same as H2 but with the DB's combine measure in
place of his in-game turn time:
  sep_gain ~ combine_measure + route + WR speed + depth + coverage + cushion,
  random intercepts for DB and WR.
Test: 95% CI for the combine coefficient excludes 0. Run once each for the
90-degree break time (primary) and the 40 time (comparison).

Usage:  python scripts/fit_h3_sep.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_h2 import fit, prepare  # noqa: E402
from hipflip.io import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def main():
    d = prepare(pd.read_parquet(PROC / "h2_sample.parquet"))
    comb = pd.read_parquet(PROC / "combine_breaks.parquet")
    forty = load_table("combine_results")[["nfl_id", "forty"]]
    d = d.merge(comb, on="nfl_id").merge(forty, on="nfl_id")
    for x, unit, label in (("d90_time_to_drive_s", 0.1, "+0.1 s of combine break time"),
                           ("forty", 0.1, "+0.1 s of 40 time")):
        dd = d.dropna(subset=[x])
        r = fit(dd, x)
        b, se = r.params[x] * unit, r.bse[x] * unit
        print(f"{label:<32} n={len(dd):>4} flips, {dd.db.nunique():>2} DBs: "
              f"{b:+.3f} yd separation (95% CI {b - 1.96*se:+.3f} to {b + 1.96*se:+.3f})")


if __name__ == "__main__":
    main()