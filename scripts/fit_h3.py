"""H3: does the combine backpedal break predict the game Hip Flip Score
better than the 40-yard dash?

Game score: flip_score_adj (context-adjusted turn time; < 0 = faster).
DBs with at least MIN_FLIPS game flips (min 10 per half from the H2 analysis).
Leave-one-out R^2 for (a) combine break, (b) 40 time, (c) both.
Supported if R^2(a) > R^2(b) with a bootstrap 95% CI of the difference above 0.

Usage:  python scripts/fit_h3.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hipflip.io import load_table

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MIN_FLIPS = 20
N_BOOT = 2000
PRIMARY = "d90_time_to_drive_s"


def loo_r2(y: np.ndarray, X: np.ndarray) -> float:
    """Leave-one-out R^2 for OLS, via the hat-matrix shortcut."""
    X = np.column_stack([np.ones(len(y)), X])
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    resid = y - H @ y
    press = np.sum((resid / (1 - np.diag(H))) ** 2)
    return 1 - press / np.sum((y - y.mean()) ** 2)


def oob_r2(y_tr, X_tr, y_te, X_te) -> float:
    """Fit OLS on the bootstrap sample, score R^2 on the players left out of it."""
    A = np.column_stack([np.ones(len(y_tr)), X_tr])
    beta = np.linalg.pinv(A) @ y_tr
    pred = np.column_stack([np.ones(len(y_te)), X_te]) @ beta
    return 1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_te.mean()) ** 2)


def main():
    score = pd.read_parquet(PROC / "flip_score.parquet")
    comb = pd.read_parquet(PROC / "combine_breaks.parquet")
    forty = load_table("combine_results")[["nfl_id", "forty"]]
    d = (score[score.n_flips >= MIN_FLIPS].merge(comb, on="nfl_id").merge(forty, on="nfl_id")
         .dropna(subset=["flip_score_adj", PRIMARY, "forty"]))
    print(f"H3 sample: {len(d)} DBs with >= {MIN_FLIPS} game flips, a 90-drill rep and a 40 time")
    print("\nCorrelations with the game score (flip_score_adj):")
    for c in (PRIMARY, "d90_speed_1s", "d45_speed_1s", "forty"):
        dd = d.dropna(subset=[c])
        print(f"   {c:<22} r = {np.corrcoef(dd[c], dd.flip_score_adj)[0, 1]:+.2f}  (n={len(dd)})")

    y = d.flip_score_adj.to_numpy()
    sets = {"a": [PRIMARY], "b": ["forty"], "c": [PRIMARY, "forty"]}
    r2 = {k: loo_r2(y, d[v].to_numpy()) for k, v in sets.items()}
    print("\nLeave-one-out R^2:  (a) combine break {a:.3f}   (b) 40 time {b:.3f}   (c) both {c:.3f}"
          .format(**r2))

    rng = np.random.default_rng(2027)
    diffs = []
    # out-of-bag bootstrap: LOO on resampled data would leak through duplicated players
    for _ in range(N_BOOT):
        i = rng.integers(0, len(d), len(d))
        oob = np.setdiff1d(np.arange(len(d)), i)
        if len(oob) < 3:
            continue
        ra, rb = (oob_r2(y[i], d[v].to_numpy()[i], y[oob], d[v].to_numpy()[oob])
                  for v in (sets["a"], sets["b"]))
        diffs.append(ra - rb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"R^2(a) - R^2(b) = {r2['a'] - r2['b']:+.3f}  (out-of-bag bootstrap 95% CI {lo:+.3f} to {hi:+.3f})")
    print("H3:", "SUPPORTED" if (r2["a"] > r2["b"] and lo > 0) else "not supported")


if __name__ == "__main__":
    main()