"""H2, step 1: one row per v1 flip where the DB is covering a tracked WR,
with the outcome (separation gained) and the model covariates.

Matchup rule: the tracked offensive WR nearest the DB at the flip start,
kept only if within MATCH_MAX_YD yards.
Outcome: DB-WR distance 1.0 s after the flip ends minus the distance at the
flip start (yd). Positive = the receiver gained separation.

Needs data/processed/clean_{season}.parquet and flips_v1.parquet.
Usage:  python scripts/build_h2_sample.py          # 2023 2024 2025
Writes  data/processed/h2_sample.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hipflip.io import load_table, load_tracking
from hipflip.standardize import play_directions, standardize

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
KEY = ["game_id", "play_id", "nfl_id"]
PLAY = ["game_id", "play_id"]
MATCH_MAX_YD = 10.0
AFTER = pd.Timedelta(seconds=1)
FIXED_WINDOW = pd.Timedelta(seconds=3.2)   # max turn time 2.2 s + 1 s, same for every flip


def los_x(pp: pd.DataFrame) -> pd.DataFrame:
    """Line of scrimmage x in standardized coordinates (offense toward +x)."""
    p = pp.dropna(subset=["yardline_number"]).groupby(PLAY, as_index=False).first()
    own = p.yardline_side.eq(p.possession_team) | p.yardline_number.eq(50)
    p["los_x"] = np.where(own, 10 + p.yardline_number, 110 - p.yardline_number)
    return p[PLAY + ["los_x"]]


def tracked_wrs(pp, players, season):
    ids = pp.merge(players[["nfl_id", "nfl_position"]], on="nfl_id")
    ids = ids[ids.nfl_position.eq("WR") & ids.team_abbr.eq(ids.possession_team)]
    trk = load_tracking(season, columns=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "o", "dir"])
    wr = standardize(trk.merge(ids[KEY + ["route_ran"]], on=KEY), play_directions(pp))
    return wr.rename(columns={"nfl_id": "wr_id"})[
        PLAY + ["wr_id", "time", "x", "y", "s", "route_ran"]]


def season_sample(season, flips, pp, players, los):
    db = pd.read_parquet(PROC / f"clean_{season}.parquet")
    pos = db[KEY + ["frame_id", "time", "x", "y"]]
    f = flips[flips.season.eq(season)]
    f = f.merge(pos.rename(columns={"frame_id": "start_frame", "time": "t0", "x": "x0", "y": "y0"}),
                on=KEY + ["start_frame"])
    f = f.merge(pos[KEY + ["frame_id", "time"]].rename(columns={"frame_id": "end_frame", "time": "t_end"}),
                on=KEY + ["end_frame"])
    f["t1"] = f.t_end + AFTER
    ctx = db.drop_duplicates(KEY)[KEY + ["season_type", "team_coverage_type",
                                         "team_coverage_man_zone", "cushion"]]
    f = f.merge(ctx, on=KEY)

    wr = tracked_wrs(pp, players, season)
    # nearest tracked WR at the flip start
    m = f.merge(wr.rename(columns={"time": "t0", "x": "wx0", "y": "wy0", "s": "wr_speed0"}),
                on=PLAY + ["t0"])
    m["sep0"] = np.hypot(m.x0 - m.wx0, m.y0 - m.wy0)
    m = m.sort_values("sep0").drop_duplicates(KEY + ["flip_num"])
    m = m[m.sep0.le(MATCH_MAX_YD)]
    # positions 1 s after the flip ends
    m = m.merge(wr[PLAY + ["wr_id", "time", "x", "y"]]
                .rename(columns={"time": "t1", "x": "wx1", "y": "wy1"}), on=PLAY + ["wr_id", "t1"])
    m = m.merge(pos[KEY + ["time", "x", "y"]].rename(columns={"time": "t1", "x": "x1", "y": "y1"}),
                on=KEY + ["t1"])
    m["sep1"] = np.hypot(m.x1 - m.wx1, m.y1 - m.wy1)
    m["sep_gain"] = m.sep1 - m.sep0
        # sensitivity outcome: same window length for every flip (NaN if the play ended)
    m["t_fix"] = m.t0 + FIXED_WINDOW
    m = m.merge(wr[PLAY + ["wr_id", "time", "x", "y"]]
                .rename(columns={"time": "t_fix", "x": "wxf", "y": "wyf"}),
                on=PLAY + ["wr_id", "t_fix"], how="left")
    m = m.merge(pos[KEY + ["time", "x", "y"]].rename(columns={"time": "t_fix", "x": "xf", "y": "yf"}),
                on=KEY + ["t_fix"], how="left")
    m["sep_gain_fixed"] = np.hypot(m.xf - m.wxf, m.yf - m.wyf) - m.sep0
    m = m.merge(los, on=PLAY, how="left")
    m["depth"] = m.x0 - m.los_x
    return m


def main(seasons):
    pp, players = load_table("player_play"), load_table("players")
    flips = pd.read_parquet(PROC / "flips_v1.parquet")
    los = los_x(pp)
    out = []
    for season in seasons:
        s = season_sample(season, flips, pp, players, los)
        print(f"{season}: {len(s):,} flips matched to a tracked WR within {MATCH_MAX_YD:g} yd")
        out.append(s)
    out = pd.concat(out, ignore_index=True)
    cols = KEY + ["wr_id", "season", "season_type", "flip_num", "turn_time_s", "turn_angle_deg",
                  "vx_lost", "vx_1s", "turn_side", "sep0", "sep1", "sep_gain", "sep_gain_fixed", "wr_speed0",
                  "route_ran", "depth", "team_coverage_type", "team_coverage_man_zone", "cushion"]
    out[cols].to_parquet(PROC / "h2_sample.parquet", index=False)
    reg = out[out.season_type.ne("PRE")]
    print(f"\nAll: {len(out):,} flips, {out.nfl_id.nunique()} DBs, {out.wr_id.nunique()} WRs "
          f"({len(reg):,} outside preseason)")
    print(out[["sep0", "sep_gain", "depth", "cushion", "wr_speed0"]].describe().round(2).to_string())


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [2023, 2024, 2025])