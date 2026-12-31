"""H3, step 1: measure the backpedal-to-drive transition in the combine
backpedal drills, using dir and speed only (the combine has no `o`).

Per rep:
  backpedal line = mean direction over the first 0.8 s of movement (s >= 1 yd/s)
  break          = first frame where dir is >= 20 deg off that line for 3 frames
  time_to_drive  = time from the break until speed reaches 5 yd/s (interpolated)
  speed_1s       = speed 1.0 s after the break
Primary:   90-degree break drill (1 rep per DB).
Secondary: 45-degree transition drill, speed_1s only (2 reps, shrunk).

Usage:  python scripts/combine_breaks.py
Writes  data/processed/combine_breaks.parquet   one row per DB
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hipflip.angles import circular_mean, wrap180
from hipflip.io import load_table

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
HZ = 10
DRILLS = {"BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": "d90",
          "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION": "d45"}
DEV_DEG, HOLD, DRIVE_YDS = 20, 3, 5.0


def rep_break(s: np.ndarray, d: np.ndarray) -> dict | None:
    moving = np.flatnonzero(s >= 1.0)
    if len(moving) < 15:
        return None
    st = moving[0]
    line = circular_mean(d[st:st + 8])
    off = np.abs(wrap180(d - line)) >= DEV_DEG
    brk = next((i for i in range(st + 8, len(s) - HOLD) if off[i:i + HOLD].all()), None)
    if brk is None:
        return None
    after = s[brk:]
    hit = np.flatnonzero(after >= DRIVE_YDS)
    if len(hit) == 0:
        t_drive = np.nan
    elif hit[0] == 0:
        t_drive = 0.0
    else:  # linear interpolation between the frames either side of 5 yd/s
        k = hit[0]
        t_drive = (k - 1 + (DRIVE_YDS - after[k - 1]) / (after[k] - after[k - 1])) / HZ
    return {"speed_at_break": s[brk], "time_to_drive_s": t_drive,
            "speed_1s": s[brk + HZ] if brk + HZ < len(s) else np.nan}


def shrink(df: pd.DataFrame, col: str) -> pd.Series:
    """Empirical-Bayes player means (only possible with repeated reps)."""
    g = df.groupby("nfl_id")[col].agg(["mean", "count", "var"])
    within = g["var"].mean()
    between = max(g["mean"].var() - (within / g["count"]).mean(), 1e-9)
    w = between / (between + within / g["count"])
    return w * g["mean"] + (1 - w) * df[col].mean()


def main():
    ct = load_table("combine_tracking")
    ct = ct[ct.entity_type.eq("PLAYER") & ct.drill_name.isin(DRILLS)]
    ct = ct.sort_values(["nfl_id", "drill_name", "attempt", "time"])
    rows = []
    for (pid, drill, att), g in ct.groupby(["nfl_id", "drill_name", "attempt"]):
        r = rep_break(g.s.to_numpy(), g.dir.to_numpy())
        if r is not None:
            rows.append({"nfl_id": pid, "drill": DRILLS[drill], "attempt": att, **r})
    reps = pd.DataFrame(rows)
    print(reps.groupby("drill")[["speed_at_break", "time_to_drive_s", "speed_1s"]]
          .describe().T.round(2).to_string())

    d90 = (reps[reps.drill.eq("d90")].groupby("nfl_id")[["time_to_drive_s", "speed_1s"]].mean()
           .add_prefix("d90_"))
    r45 = reps[reps.drill.eq("d45")]
    # in the 45 drill the break comes after the DB is already past 5 yd/s,
    # so only speed_1s is meaningful there
    d45 = shrink(r45.dropna(subset=["speed_1s"]), "speed_1s").rename("d45_speed_1s").to_frame()
    # rep-to-rep agreement in the 45 drill (first two reps)
    r45 = r45.sort_values("attempt").assign(rk=lambda x: x.groupby("nfl_id").cumcount())
    w = r45.pivot_table(index="nfl_id", columns="rk", values="speed_1s")
    if {0, 1} <= set(w.columns):
        print(f"\n45-drill rep-to-rep r (speed_1s): {w[[0, 1]].dropna().corr().iloc[0, 1]:.2f} "
              f"(n={len(w[[0, 1]].dropna())})")
    out = d90.join(d45, how="outer")
    out.reset_index().to_parquet(PROC / "combine_breaks.parquet", index=False)
    print(f"\nWrote combine_breaks.parquet ({len(out)} DBs, {d90.shape[0]} with a 90-drill rep)")


if __name__ == "__main__":
    main()