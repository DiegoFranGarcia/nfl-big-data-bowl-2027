import pandas as pd

DB_POSITIONS = ("CB", "FS", "SS", "DB")
DROPBACK_RESULTS = ("C", "I", "IN", "S", "R")
KEY = ["game_id", "play_id", "nfl_id"]
CONTEXT = ["team_abbr", "possession_team", "pass_result", "down", "yards_to_go",
           "lined_up_position", "coverage_assignment", "team_coverage_man_zone",
           "team_coverage_type", "cushion"]

def rookie_db_snaps(player_play, games, players,
                    season_types=("PRE", "REG", "POST")) -> pd.DataFrame:
    """One row per rookie DB defensive snap on a dropback play."""
    pp = (player_play
          .merge(games[["game_id", "season", "season_type"]], on="game_id")
          .merge(players[["nfl_id", "nfl_position", "draft_year"]], on="nfl_id"))
    keep = (pp.nfl_position.isin(DB_POSITIONS)
            & pp.season.eq(pp.draft_year)            # rookie season
            & pp.team_abbr.ne(pp.possession_team)    # on defense
            & pp.pass_result.isin(DROPBACK_RESULTS)  # dropback play
            & pp.season_type.isin(season_types))
    cols = KEY + ["season", "season_type", "nfl_position"] + CONTEXT
    return pp.loc[keep, cols].reset_index(drop=True)

def add_frame_id(trk: pd.DataFrame) -> pd.DataFrame:
    """Integer frame number per player-play from `time` (10 Hz, starts at 0)."""
    t0 = trk.groupby(KEY)["time"].transform("min")
    trk["frame_id"] = ((trk["time"] - t0).dt.total_seconds() * 10).round().astype("int32")
    return trk

def filter_rookie_db_dropbacks(trk, snaps) -> pd.DataFrame:
    """Tracking frames for the snaps in `snaps`, with play context and frame_id."""
    out = trk.merge(snaps, on=KEY, how="inner")
    out = out.sort_values(KEY + ["time"], ignore_index=True)
    return add_frame_id(out)