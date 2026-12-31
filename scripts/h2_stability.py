"""H2 follow-ups: is the per-DB score stable, and does the effect survive
other matchup cutoffs?

1. Separation score: DB random effect from the H2 model, fit separately on
   two halves of the games. Pre-registered stability gate: r >= 0.5.
2. Turn-time score: each DB's mean turn time over all v1 flips, shrunk toward
   the overall mean (empirical Bayes), same split-half test.
3. Robustness: the H2 turn-time effect at matchup cutoffs of 3, 5, 7, 10 yd.

Splits are by game (a DB's flips from one game stay together), repeated
N_SPLITS times with different seeds; we report the median r.
Usage:  python scripts/h2_stability.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_h2 import fit, prepare  # noqa: E402
from hipflip.io import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
N_SPLITS = 20
MIN_FLIPS_HALF = 5          # a DB needs this many flips in each half to be compared


def game_halves(games: pd.Series, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    ids = games.unique()
    half_a = set(rng.choice(ids, size=len(ids) // 2, replace=False))
    return games.isin(half_a)


def db_effects(d: pd.DataFrame) -> pd.Series:
    """DB random intercepts (BLUPs) from the H2 model."""
    r = fit(d)
    re = r.random_effects[1]
    re = re[re.index.str.startswith("db[")]
    re.index = re.index.str.extract(r"\[C\(db\)\[(.+)\]\]")[0]
    return re


def shrunk_means(f: pd.DataFrame, col: str = "turn_time_s") -> pd.Series:
    """Empirical-Bayes mean per DB: pulls DBs with few flips toward the overall mean."""
    g = f.groupby("nfl_id")[col].agg(["mean", "count", "var"])
    within = g["var"].mean()
    between = max(g["mean"].var() - (within / g["count"]).mean(), 1e-9)
    w = between / (between + within / g["count"])
    return w * g["mean"] + (1 - w) * f[col].mean()


def split_half(data, score_fn, min_n, label):
    rs = []
    for seed in range(N_SPLITS):
        a = game_halves(data.game_id, seed)
        na = data[a].groupby("nfl_id").size()
        nb = data[~a].groupby("nfl_id").size()
        keep = na[na >= min_n].index.intersection(nb[nb >= min_n].index)
        if len(keep) < 5:
            continue
        sa, sb = score_fn(data[a]), score_fn(data[~a])
        sa.index, sb.index = sa.index.astype(str), sb.index.astype(str)
        k = keep.astype(str)
        rs.append(np.corrcoef(sa.reindex(k), sb.reindex(k))[0, 1])
    r = np.median(rs) if rs else np.nan
    sb = 2 * r / (1 + r) if rs else np.nan  # Spearman-Brown: reliability of the full sample
    print(f"{label}: median split-half r = {r:.2f} over {len(rs)} splits "
          f"(full-sample reliability {sb:.2f}), DBs compared ~{len(keep) if rs else 0}, "
          f"gate r >= 0.5: {'PASS' if r >= 0.5 else 'FAIL'}")
    return r


def main():
    h2 = pd.read_parquet(PROC / "h2_sample.parquet")
    d = prepare(h2)

    print("1. Separation score (DB random effect from the H2 model)")
    split_half(d, db_effects, MIN_FLIPS_HALF, "   separation score")

    print("\n2. Turn-time score (shrunk mean turn time, all v1 flips)")
    flips = pd.read_parquet(PROC / "flips_v1.parquet")
    games = load_table("games")[["game_id", "season_type"]]
    flips = flips.merge(games, on="game_id")
    flips = flips[flips.season_type.eq("REG")]
    for min_n in (5, 10, 20):
        split_half(flips, shrunk_means, min_n, f"   min {min_n:>2} flips per half")
    n = flips.groupby("nfl_id").size()
    print(f"   flips per DB: median {n.median():.0f}, 25% {n.quantile(.25):.0f}, "
          f"75% {n.quantile(.75):.0f} ({len(n)} DBs)")

    print("\n3. Robustness: H2 effect per +0.1 s of turn time by matchup cutoff")
    for yd in (3, 5, 7, 10):
        dd = prepare(h2, match_yd=yd)
        r = fit(dd)
        b, se = r.params["turn_time_s"], r.bse["turn_time_s"]
        print(f"   <= {yd:>2} yd: n={len(dd):>4}  {0.1*b:+.3f} yd "
              f"(95% CI {0.1*(b-1.96*se):+.3f} to {0.1*(b+1.96*se):+.3f})")


if __name__ == "__main__":
    main()