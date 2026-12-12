"""Audit one season of game tracking and print a Markdown summary.

Usage:  python scripts/audit_tracking.py 2024
Reads data/interim/{game_tracking_YYYY, player_play, games, players}.parquet.
Paste the printed output back into the project thread.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "data" / "interim"
DBS = {"CB", "FS", "SS", "DB"}
DROPBACK = {"C", "I", "IN", "S", "R"}


def wrap180(a):
    return 180.0 - np.mod(180.0 - a, 360.0)


def main(season: int) -> None:
    trk = pd.read_parquet(INT / f"game_tracking_{season}.parquet")
    pp = pd.read_parquet(INT / "player_play.parquet")
    games = pd.read_parquet(INT / "games.parquet")
    players = pd.read_parquet(INT / "players.parquet")
    key = ["game_id", "play_id", "nfl_id"]
    out = [f"## game_tracking_{season}", ""]
    w = out.append

    # Size and keys
    w(f"- rows: {len(trk):,}; games: {trk.game_id.nunique():,}; "
      f"plays: {trk[['game_id','play_id']].drop_duplicates().shape[0]:,}; "
      f"players: {trk.nfl_id.nunique():,}")
    g = trk[["game_id"]].drop_duplicates().merge(games, on="game_id", how="left")
    w(f"- games by season/type: {g.groupby(['season','season_type']).size().to_dict()}")
    dups = trk.duplicated(key + ["time"]).sum()
    w(f"- duplicate (game, play, player, time) rows: {dups:,}")
    w(f"- missing values: { {c: int(n) for c, n in trk.isna().sum().items() if n} }")

    # Who is tracked
    pl = trk[["nfl_id"]].drop_duplicates().merge(players, on="nfl_id", how="left")
    w(f"- tracked players not in players.csv: {pl.display_name.isna().sum()}")
    w(f"- tracked players by draft year: {pl.draft_year.value_counts().sort_index().to_dict()}")
    w(f"- tracked players by position: {pl.nfl_position.value_counts().to_dict()}")

    # Ranges
    desc = trk[["x", "y", "s", "a", "dis", "o", "dir"]].describe().T[["min", "max"]].round(2)
    w(f"- ranges (min, max): {desc.apply(tuple, axis=1).to_dict()}")
    w(f"- o == 360: {(trk.o == 360).sum()}; dir == 360: {(trk.dir == 360).sum()}")

    # Frame rate and play length
    trk["time"] = pd.to_datetime(trk["time"])
    trk = trk.sort_values(key + ["time"]).reset_index(drop=True)
    grp = trk.groupby(key, sort=False)
    dt = grp["time"].diff().dt.total_seconds().mul(1000).round()
    w(f"- frame interval ms (top 5): {dt.value_counts().head(5).to_dict()}")
    snap = trk.loc[trk.event == "ball_snap"].groupby(key)["time"].first().rename("t_snap")
    span = grp["time"].agg(["min", "max"]).join(snap)
    w(f"- player-plays with no ball_snap event: {span.t_snap.isna().sum():,} of {len(span):,}")
    w(f"- median s before snap: {(span.t_snap - span['min']).dt.total_seconds().median():.1f}; "
      f"after snap: {(span['max'] - span.t_snap).dt.total_seconds().median():.1f}")
    w(f"- top events: {trk.event.value_counts().head(8).to_dict()}")

    # Angle checks: dir convention (0 = +y, clockwise) and orientation jumps
    dx, dy = grp["x"].diff(), grp["y"].diff()
    fast = (trk.s > 3) & dx.notna()
    err = np.abs(wrap180(trk.dir[fast] - np.degrees(np.arctan2(dx[fast], dy[fast]))))
    w(f"- dir vs movement heading (0=+y, clockwise): mean err {err.mean():.2f} deg, p95 {err.quantile(.95):.2f}")
    do = np.abs(wrap180(grp["o"].diff()))
    w(f"- frame-to-frame o change: median {do.median():.2f}, p99 {do.quantile(.99):.2f}, >90 deg jumps {int((do > 90).sum()):,}")

    # Play direction check: offense should move toward +x when play_direction == right
    p = pp.merge(games[["game_id", "season", "season_type"]], on="game_id")
    p = p[p.season == season].merge(players[["nfl_id", "nfl_position", "draft_year"]], on="nfl_id")
    end = grp[["x"]].last().join(trk.loc[trk.event == "ball_snap"].groupby(key)["x"].first().rename("x_snap"))
    end["dx"] = end.x - end.x_snap
    chk = p.set_index(key).join(end, how="inner")
    chk["off"] = chk.team_abbr == chk.possession_team
    w(f"- mean x gain after snap by play_direction/offense: "
      f"{chk.groupby(['play_direction','off']).dx.mean().round(2).to_dict()}")

    # Join coverage
    tk = trk[key].drop_duplicates()
    m = p[key].merge(tk, on=key, how="outer", indicator=True)._merge.value_counts().to_dict()
    w(f"- player_play vs tracking keys: {m}")

    # Sample: rookie DBs and their coverage snaps
    p["rookie"] = p.season == p.draft_year
    p["on_def"] = p.team_abbr != p.possession_team
    p["dropback"] = p.pass_result.isin(DROPBACK)
    p = p.merge(tk.assign(tracked=True), on=key, how="left").fillna({"tracked": False})
    rdb = p[p.nfl_position.isin(DBS) & p.rookie & p.on_def]
    cov = rdb[rdb.dropback]
    w(f"- rookie DBs: {rdb.nfl_id.nunique()}; defensive snaps {len(rdb):,}; dropback snaps {len(cov):,} "
      f"(tracked {int(cov.tracked.sum()):,}); with coverage_assignment {cov.coverage_assignment.notna().sum():,}; "
      f"MAN {int((cov.coverage_assignment == 'MAN').sum()):,}")
    w(f"- rookie DB dropback snaps by season_type: {cov.season_type.value_counts().to_dict()}")
    wr = p[(p.nfl_position == "WR") & ~p.on_def]
    pk = ["game_id", "play_id"]
    db_plays = cov[pk].drop_duplicates()
    for label, sub in [("a rookie WR", wr[wr.rookie]), ("any tracked WR", wr[wr.tracked])]:
        both = db_plays.merge(sub[pk].drop_duplicates(), on=pk)
        both = both.merge(games[["game_id", "season_type"]], on="game_id")
        w(f"- rookie DB dropback plays with {label}: {len(both):,} {both.season_type.value_counts().to_dict()}")
    print("\n".join(out))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2023)
