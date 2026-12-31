"""Exploratory (logged in the change log): a context-adjusted Hip Flip Score.

Each DB's score is his random intercept from a mixed model of turn time on
the play context, so a DB isn't rewarded or punished for the routes and
coverages he happens to face:
  turn_time ~ alignment + coverage assignment + coverage type + depth
              + time since snap + cushion, random intercept per DB.
Compared with the raw shrunk mean using the same split-half test as H2.

Usage:  python scripts/flip_score.py          # 2023 2024 2025
Writes  data/processed/flip_score.parquet   one row per DB
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_h2_sample import los_x  # noqa: E402
from h2_stability import shrunk_means, split_half  # noqa: E402
from hipflip.io import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
KEY = ["game_id", "play_id", "nfl_id"]
CONTEXT = "C(align) + C(assign) + C(cov) + depth + t_since_snap + cushion_f + cushion_missing"
# "MLE on the boundary" is expected when a half-sample has little DB variance
warnings.filterwarnings("ignore", message="The MLE may be on the boundary")
MIN_LEVEL = 50              # rarer categories are merged into OTHER


def flips_with_context(seasons):
    flips = pd.read_parquet(PROC / "flips_v1.parquet")
    los = los_x(load_table("player_play"))
    out = []
    for season in seasons:
        db = pd.read_parquet(PROC / f"clean_{season}.parquet")
        snap = (db[db.event.eq("ball_snap")].groupby(KEY)["time"].min().rename("snap_time"))
        db = db[db.season_type.eq("REG")]          # rules: link to regular-season play
        ctx = db.drop_duplicates(KEY)[KEY + ["lined_up_position", "coverage_assignment",
                                             "team_coverage_type", "cushion"]]
        start = db[KEY + ["frame_id", "time", "x"]].rename(columns={"frame_id": "start_frame"})
        f = (flips[flips.season.eq(season)].merge(start, on=KEY + ["start_frame"])
             .merge(ctx, on=KEY).merge(snap, on=KEY, how="left")
             .merge(los, on=["game_id", "play_id"], how="left"))
        out.append(f)
    f = pd.concat(out, ignore_index=True)
    f["depth"] = f.x - f.los_x
    f["t_since_snap"] = (f.time - f.snap_time).dt.total_seconds()
    f["cushion_missing"] = f.cushion.isna().astype(int)
    f["cushion_f"] = f.cushion.fillna(f.cushion.median())
    f["align"] = f.lined_up_position.fillna("NONE")
    f["assign"] = f.coverage_assignment.fillna("NONE")
    f["cov"] = f.team_coverage_type.fillna("NONE")     # blank in preseason
    for c in ("align", "assign", "cov"):
        n = f[c].value_counts()
        f.loc[f[c].map(n) < MIN_LEVEL, c] = "OTHER"
    return f.dropna(subset=["depth", "t_since_snap"])


def fit_scores(f: pd.DataFrame) -> pd.DataFrame:
    """DB random intercepts (turn time vs a typical DB in the same context, s) and their
    standard errors (square root of each DB's conditional variance)."""
    r = smf.mixedlm(f"turn_time_s ~ {CONTEXT}", f, groups="nfl_id").fit(reml=True)
    return pd.DataFrame({
        "flip_score_adj": {k: v.iloc[0] for k, v in r.random_effects.items()},
        "flip_score_se": {k: float(np.sqrt(c.iloc[0, 0])) for k, c in r.random_effects_cov.items()},
    })


def adjusted_scores(f: pd.DataFrame) -> pd.Series:
    """DB random intercepts only (what split_half needs)."""
    return fit_scores(f)["flip_score_adj"]


def main(seasons):
    f = flips_with_context(seasons)
    print(f"{len(f):,} flips with context, {f.nfl_id.nunique()} DBs")
    print("\nSplit-half stability (gate r >= 0.5):")
    for min_n in (5, 10, 20):
        split_half(f, shrunk_means, min_n, f"   raw       min {min_n:>2}")
        split_half(f, adjusted_scores, min_n, f"   adjusted  min {min_n:>2}")
    n = f.groupby("nfl_id").size().rename("n_flips")
    score = pd.concat([fit_scores(f),
                       shrunk_means(f).rename("turn_time_shrunk"), n], axis=1)
    score.index.name = "nfl_id"
    score.reset_index().to_parquet(PROC / "flip_score.parquet", index=False)
    print(f"\nWrote flip_score.parquet ({len(score)} DBs). "
          "flip_score_adj < 0 = turns faster than a typical DB in the same spots.")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [2023, 2024, 2025])