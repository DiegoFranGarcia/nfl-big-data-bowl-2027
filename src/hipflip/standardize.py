import pandas as pd
from hipflip.angles import flip_180

FIELD_LENGTH, FIELD_WIDTH = 120.0, 53.3

def play_directions(player_play: pd.DataFrame) -> pd.DataFrame:
    """One play_direction per (game_id, play_id); ignores the few NA rows."""
    return (player_play.dropna(subset=["play_direction"])
            .groupby(["game_id", "play_id"], as_index=False)["play_direction"].first())

def standardize(trk: pd.DataFrame, directions: pd.DataFrame) -> pd.DataFrame:
    """Rotate plays going left by 180 deg so every offense moves toward +x."""
    out = trk.merge(directions, on=["game_id", "play_id"], how="inner")
    left = out["play_direction"].eq("left")
    out.loc[left, "x"] = FIELD_LENGTH - out.loc[left, "x"]
    out.loc[left, "y"] = FIELD_WIDTH - out.loc[left, "y"]
    for col in ("o", "dir"):
        out.loc[left, col] = flip_180(out.loc[left, col])
    out["was_left"] = left
    return out