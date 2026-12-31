"""Phase 2, step 1: run the frozen v1 detector on every cleaned rookie-DB
dropback snap, all seasons, and save one flips table plus one snaps table.

Needs data/processed/clean_{season}.parquet from make_label_sample.py.

Usage:  python scripts/build_flips.py            # 2023 2024 2025
Writes
  data/processed/flips_v1.parquet   one row per detected flip
  data/processed/snaps_v1.parquet   one row per DB snap (n_flips = 0 if none)
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

from hipflip.detect import detect_flips

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
KEY = ["game_id", "play_id", "nfl_id"]
RULES = yaml.safe_load(open(ROOT / "config" / "rules_v1.yaml"))


def main(seasons: list[int]) -> None:
    flips, snaps = [], []
    for season in seasons:
        db = pd.read_parquet(PROC / f"clean_{season}.parquet")
        f = detect_flips(db, RULES).assign(season=season)
        s = db[KEY].drop_duplicates().assign(season=season)
        s = s.merge(f.groupby(KEY).size().rename("n_flips").reset_index(), on=KEY, how="left")
        s["n_flips"] = s["n_flips"].fillna(0).astype(int)
        flips.append(f)
        snaps.append(s)
        print(f"{season}: {len(s):,} snaps, {len(f):,} flips, "
              f"{(s.n_flips > 0).mean():.1%} of snaps have one")
    flips = pd.concat(flips, ignore_index=True)
    snaps = pd.concat(snaps, ignore_index=True)
    flips.to_parquet(PROC / "flips_v1.parquet", index=False)
    snaps.to_parquet(PROC / "snaps_v1.parquet", index=False)
    print(f"\nAll: {len(snaps):,} snaps, {len(flips):,} flips, "
          f"{snaps.nfl_id.nunique()} players")
    print(flips[["turn_time_s", "turn_angle_deg", "speed_start", "vx_lost", "vx_1s"]]
          .describe().round(2).to_string())
    print(flips.turn_side.value_counts().to_string())


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [2023, 2024, 2025])