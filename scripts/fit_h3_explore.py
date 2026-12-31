"""H3 exploratory (logged in the change log before running): do other combine movement
measures predict the game Hip Flip Score?

Fixed before looking at any result (2026-12-26). From the 90-degree backpedal drill
(dir and speed only; break found exactly as in combine_breaks.py):
  d90_speed_lost   peak speed in the 0.5 s before the break minus the lowest speed
                   in the 0.5 s after it (yd/s)
  d90_turn_rate    fastest change in direction of travel from 0.3 s before to 0.8 s
                   after the break (deg/s). Smoothing fixed in advance: direction is
                   smoothed with a 3-frame centred circular mean (smooth_angle), then
                   differenced frame to frame; only frames with speed >= 1 yd/s count.
  d90_bp_speed     mean speed in the 0.5 s before the break (yd/s)
Timed drills (not tracking, so not part of the required link):
  three_cone, short_shuttle (s)
Game score: flip_score_adj for DBs with >= MIN_FLIPS flips (same sample rule as H3);
below 0 = turns quicker than a typical DB in the same spots.
Expected sign of r with the game score, fixed in advance:
  d90_speed_lost  +  (losing more speed at the break = slower game turns)
  d90_turn_rate   -  (turning direction faster = quicker game turns)
  d90_bp_speed    -  (weak guess: a faster backpedal = quicker game turns)
  three_cone      +  (a slower time = slower game turns)
  short_shuttle   +  (a slower time = slower game turns)
Each measure: Pearson r with a 95% CI, Spearman rho, and p. Five tests, so a
measure counts only if p < 0.01 in the expected direction. Exploratory either way.

Usage:  python scripts/fit_h3_explore.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combine_breaks import DEV_DEG, HOLD, HZ  # noqa: E402
from hipflip.angles import circular_mean, smooth_angle, turn_rate, wrap180  # noqa: E402
from hipflip.io import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MIN_FLIPS = 20
ALPHA = 0.01
HALF = HZ // 2                    # 0.5 s in frames
DRILL = "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"
EXPECTED = {"d90_speed_lost": +1, "d90_turn_rate": -1, "d90_bp_speed": -1,
            "three_cone": +1, "short_shuttle": +1}


def find_break(s: np.ndarray, d: np.ndarray) -> int | None:
    """Same rule as combine_breaks.rep_break: first frame >= 20 deg off the backpedal
    line (mean direction over the first 0.8 s of movement) for 3 frames."""
    moving = np.flatnonzero(s >= 1.0)
    if len(moving) < 15:
        return None
    st = moving[0]
    line = circular_mean(d[st:st + 8])
    off = np.abs(wrap180(d - line)) >= DEV_DEG
    return next((i for i in range(st + 8, len(s) - HOLD) if off[i:i + HOLD].all()), None)


def rep_measures(s: np.ndarray, d: np.ndarray) -> dict | None:
    brk = find_break(s, d)
    if brk is None or brk < HALF or brk + HALF >= len(s):
        return None
    before, after = s[brk - HALF:brk], s[brk:brk + HALF + 1]
    rates = np.abs(turn_rate(smooth_angle(d, 3), dt=1 / HZ))
    lo, hi = max(1, brk - 3), min(len(s), brk + 9)
    rate = rates[lo:hi][s[lo:hi] >= 1.0]
    rate = rate[~np.isnan(rate)]
    return {"d90_speed_lost": before.max() - after.min(),
            "d90_turn_rate": rate.max() if len(rate) else np.nan,
            "d90_bp_speed": before.mean()}


def combine_table() -> pd.DataFrame:
    ct = load_table("combine_tracking")
    ct = ct[ct.entity_type.eq("PLAYER") & ct.drill_name.eq(DRILL)]
    ct = ct.sort_values(["nfl_id", "attempt", "time"])
    rows = []
    for (pid, _), g in ct.groupby(["nfl_id", "attempt"]):
        r = rep_measures(g.s.to_numpy(), g.dir.to_numpy())
        if r is not None:
            rows.append({"nfl_id": pid, **r})
    d90 = pd.DataFrame(rows).groupby("nfl_id").mean()
    timed = load_table("combine_results").set_index("nfl_id")[["three_cone", "short_shuttle"]]
    return d90.join(timed, how="outer")


def main():
    score = pd.read_parquet(PROC / "flip_score.parquet")
    d = score[score.n_flips >= MIN_FLIPS].merge(combine_table(), left_on="nfl_id",
                                                right_index=True)
    print(f"Exploratory combine measures vs game flip score (DBs with >= {MIN_FLIPS} flips)."
          f" Counts only if p < {ALPHA}.\n")
    for m, sign in EXPECTED.items():
        dd = d.dropna(subset=[m, "flip_score_adj"])
        r, p = stats.pearsonr(dd[m], dd.flip_score_adj)
        z, se = np.arctanh(r), 1 / np.sqrt(len(dd) - 3)
        rho = stats.spearmanr(dd[m], dd.flip_score_adj).statistic
        print(f"   {m:<15} n={len(dd):>3}  r = {r:+.2f} (95% CI {np.tanh(z - 1.96 * se):+.2f} "
              f"to {np.tanh(z + 1.96 * se):+.2f})  rho = {rho:+.2f}  p = {p:.3f}  "
              f"expected {'+' if sign > 0 else '-'}  "
              f"{'PASSES' if (p < ALPHA and np.sign(r) == sign) else 'no'}")


if __name__ == "__main__":
    main()