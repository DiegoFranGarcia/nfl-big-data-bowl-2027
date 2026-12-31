"""Run filter -> standardize -> clean -> detect (v0) on every season, then draw
the 200-snap hand-labeling sample across all seasons.

Usage:  python scripts/make_label_sample.py            # 2023 2024 2025
"""
import sys
from pathlib import Path

import pandas as pd

from hipflip.clean import clean
from hipflip.detect import detect_flips
from hipflip.filter import filter_rookie_db_dropbacks, rookie_db_snaps
from hipflip.io import load_table, load_tracking
from hipflip.label import assign_strata, label_sheet, sample_for_labeling
from hipflip.standardize import play_directions, standardize

ROOT = Path(__file__).resolve().parents[1]
PROC, LABELS = ROOT / "data" / "processed", ROOT / "data" / "labels"


def main(seasons):
    PROC.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    pp = load_table("player_play")
    snaps = rookie_db_snaps(pp, load_table("games"), load_table("players"))
    dirs = play_directions(pp)
    strata = []
    for season in seasons:
        trk = load_tracking(season)
        db = clean(standardize(filter_rookie_db_dropbacks(trk, snaps), dirs))
        del trk
        flips = detect_flips(db)
        db.to_parquet(PROC / f"clean_{season}.parquet", index=False)
        flips.to_parquet(PROC / f"flips_v0_{season}.parquet", index=False)
        st = assign_strata(db, flips).assign(season=season)
        strata.append(st)
        print(f"{season}: {len(st):,} snaps, {len(flips):,} v0 flips, "
              f"{st.stratum.value_counts().to_dict()}")
    strata = pd.concat(strata, ignore_index=True)
    sample = sample_for_labeling(strata)
    sample.to_csv(LABELS / "label_sample.csv", index=False)
    label_sheet(sample).to_csv(LABELS / "label_sheet.csv", index=False)
    print("\nSample by group and season:")
    print(sample.groupby(["stratum", "season"]).size().unstack(fill_value=0).to_string())
    print(f"\nWrote {LABELS / 'label_sheet.csv'} ({len(sample)} rows)")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [2023, 2024, 2025])