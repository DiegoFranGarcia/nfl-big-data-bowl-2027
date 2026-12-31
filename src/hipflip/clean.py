import numpy as np
import pandas as pd
from hipflip.angles import unwrap_deg, wrap180, wrap360

KEY = ["game_id", "play_id", "nfl_id"]

def flag_frames(df, o_jump_deg=90, max_dis_yd=1.5, max_speed_yds=12.5):
    """o_spike: blip out and straight back (noise). o_jump: big change that
    persists (maybe a real turn). bad_pos: impossible step, speed or accel."""
    g = df.groupby(KEY, sort=False)["o"]

    def turn(s):  # absolute wrap-safe change
        return pd.Series(np.abs(wrap180(s)), index=df.index)

    d_in, d_out = turn(g.diff()), turn(g.diff(-1))
    back = turn(g.shift(-1) - g.shift(1))
    df["o_spike"] = (d_in > o_jump_deg) & (d_out > o_jump_deg) & (back < 45)
    df["o_jump"] = (d_in > o_jump_deg) & ~df["o_spike"]
    df["bad_pos"] = (df["dis"] > max_dis_yd) | (df["s"] > max_speed_yds) | (df["a"] < 0)
    return df

def _smooth_group(a, window):
    u = pd.Series(unwrap_deg(a)).interpolate(limit_direction="both")
    return wrap360(u.rolling(window, center=True, min_periods=1).mean().to_numpy())

def clean(df, o_jump_deg=90, max_dis_yd=1.5, max_speed_yds=12.5, smooth_window=3):
    """1. Repair o spikes from neighbours. 2. Drop player-plays with any
    bad_pos frame. 3. Add smoothed o_s, dir_s, s_s (raw columns kept)."""
    df = flag_frames(df, o_jump_deg, max_dis_yd, max_speed_yds)
    bad = df.groupby(KEY, sort=False)["bad_pos"].transform("any")
    df = df.loc[~bad].copy()
    df["o_fixed"] = df["o"].mask(df["o_spike"])
    g = df.groupby(KEY, sort=False)
    for raw, new in (("o_fixed", "o_s"), ("dir", "dir_s")):
        df[new] = g[raw].transform(lambda a: _smooth_group(a.to_numpy(), smooth_window))
    df["s_s"] = g["s"].transform(lambda s: s.rolling(smooth_window, center=True, min_periods=1).mean())
    return df.drop(columns="o_fixed")