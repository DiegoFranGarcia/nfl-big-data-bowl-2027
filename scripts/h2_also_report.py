"""H2 "also report" (pre-registered), two parts.

1. Does the Hip Flip Score add to a baseline of 40 time and average speed?
Outcome: each DB's mean separation gained in the H2 sample (regular season, WR within
5 yd), for DBs with >= MIN_SEP_FLIPS such flips and >= MIN_FLIPS flips for the score.
Baseline: 40 time + average speed (the DB's mean speed at the start of his
regular-season flips).
Full: baseline + flip_score_adj. Leave-one-out R^2 for both, with an out-of-bag
bootstrap 95% CI for the gain (same method as H3).

Note: the score and the outcome share flips, which biases toward finding a link.

2. Does the score track career success? Fixed before looking at any result:
outcome = career defensive snaps (player_career_successes.csv), turned into a
percentile within draft class so older classes don't win on years alone.
Spearman rho with flip_score_adj (DBs with >= MIN_FLIPS flips), bootstrap 95% CI.
A quicker turner (score < 0) playing more would show as rho < 0.

Usage:  python scripts/h2_also_report.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_h2 import prepare  # noqa: E402
from fit_h3 import loo_r2, oob_r2  # noqa: E402
from hipflip.io import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MIN_FLIPS = 20          # flips behind the score (same as H3)
MIN_SEP_FLIPS = 5       # H2-sample flips behind the outcome
N_BOOT = 2000
CAREER_CSV = ROOT / "data" / "raw" / "player_career_successes.csv"
warnings.filterwarnings("ignore", category=RuntimeWarning)


def per_db_table() -> pd.DataFrame:
    sep = (prepare(pd.read_parquet(PROC / "h2_sample.parquet"))
           .groupby("nfl_id").agg(sep_allowed=("sep_gain", "mean"), n_sep=("sep_gain", "size")))
    games = load_table("games")[["game_id", "season_type"]]
    flips = pd.read_parquet(PROC / "flips_v1.parquet").merge(games, on="game_id")
    speed = (flips[flips.season_type.eq("REG")]
             .groupby("nfl_id").speed_start.mean().rename("avg_speed"))
    score = pd.read_parquet(PROC / "flip_score.parquet").set_index("nfl_id")
    forty = load_table("combine_results").set_index("nfl_id").forty
    d = pd.concat([sep, speed, score[["flip_score_adj", "n_flips"]], forty], axis=1)
    return d[(d.n_flips >= MIN_FLIPS) & (d.n_sep >= MIN_SEP_FLIPS)].dropna(
        subset=["sep_allowed", "avg_speed", "flip_score_adj", "forty"])


def career_table() -> pd.DataFrame:
    score = pd.read_parquet(PROC / "flip_score.parquet")
    players = load_table("players")[["nfl_id", "draft_year"]]
    career = pd.read_csv(CAREER_CSV)[["nfl_id", "career_defensive_snaps"]]
    d = (score[score.n_flips >= MIN_FLIPS].merge(players, on="nfl_id").merge(career, on="nfl_id")
         .dropna(subset=["flip_score_adj", "career_defensive_snaps", "draft_year"]))
    d["snaps_pct_in_class"] = d.groupby("draft_year").career_defensive_snaps.rank(pct=True)
    return d


def career_check() -> None:
    d = career_table()
    rho = d.flip_score_adj.corr(d.snaps_pct_in_class, method="spearman")
    rng = np.random.default_rng(2027)
    boot = []
    for _ in range(N_BOOT):
        b = d.iloc[rng.integers(0, len(d), len(d))]
        boot.append(b.flip_score_adj.corr(b.snaps_pct_in_class, method="spearman"))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    print(f"\nCareer check: {len(d)} DBs (by class: "
          f"{', '.join(f'{k} {v}' for k, v in d.draft_year.value_counts().sort_index().items())})")
    print(f"Spearman rho, flip score vs career defensive snaps (percentile within class): "
          f"{rho:+.2f} (bootstrap 95% CI {lo:+.2f} to {hi:+.2f})")


def main():
    d = per_db_table()
    print(f"Sample: {len(d)} DBs with >= {MIN_FLIPS} flips and >= {MIN_SEP_FLIPS} matched "
          f"regular-season flips (median {d.n_sep.median():.0f} matched flips per DB)")
    print("\nCorrelations with separation allowed (mean yd gained by the receiver):")
    for c in ("flip_score_adj", "forty", "avg_speed"):
        print(f"   {c:<16} r = {np.corrcoef(d[c], d.sep_allowed)[0, 1]:+.2f}")

    y = d.sep_allowed.to_numpy()
    sets = {"base": ["forty", "avg_speed"], "full": ["forty", "avg_speed", "flip_score_adj"]}
    r2 = {k: loo_r2(y, d[v].to_numpy()) for k, v in sets.items()}
    print(f"\nLeave-one-out R^2:  baseline (40 + avg speed) {r2['base']:.3f}   "
          f"+ flip score {r2['full']:.3f}")

    rng = np.random.default_rng(2027)
    gains = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(d), len(d))
        oob = np.setdiff1d(np.arange(len(d)), i)
        if len(oob) < 3:
            continue
        rf, rb = (oob_r2(y[i], d[v].to_numpy()[i], y[oob], d[v].to_numpy()[oob])
                  for v in (sets["full"], sets["base"]))
        gains.append(rf - rb)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    print(f"Gain from the flip score: {r2['full'] - r2['base']:+.3f} "
          f"(out-of-bag bootstrap 95% CI {lo:+.3f} to {hi:+.3f})")
    print("Adds to baseline:", "YES (CI above 0)" if lo > 0 else "no (CI includes 0)")
    career_check()


if __name__ == "__main__":
    main()