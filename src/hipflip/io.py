"""Load the Parquet copies in data/interim/ with consistent types."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"


def load_tracking(season: int, columns: list[str] | None = None,
                  interim: Path = INTERIM) -> pd.DataFrame:
    """One season of game tracking, sorted by player-play and time.

    `time` is always returned as a datetime, even if the Parquet copy
    stored it as text.
    """
    df = pd.read_parquet(interim / f"game_tracking_{season}.parquet", columns=columns)
    if "time" in df:
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values(["game_id", "play_id", "nfl_id", "time"], ignore_index=True)
    return df


def load_table(name: str, interim: Path = INTERIM) -> pd.DataFrame:
    """Any other table: players, games, player_play, combine_tracking, ..."""
    df = pd.read_parquet(interim / f"{name}.parquet")
    if name == "combine_tracking":
        df["time"] = pd.to_datetime(df["time"])
    return df
