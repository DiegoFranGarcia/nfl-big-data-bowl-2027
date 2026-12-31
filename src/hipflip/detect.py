import numpy as np
import pandas as pd
from hipflip.angles import unwrap_deg, wrap180

KEY = ["game_id", "play_id", "nfl_id"]
FIELD_MID_Y = 53.3 / 2
DEFAULT_RULES = {
    "backpedal": {"min_o_dir_gap_deg": 135, "min_speed_yds": 1.0, "min_frames": 3},
    "run": {"max_o_dir_gap_deg": 45, "min_speed_yds": 2.0, "min_frames": 3},
    "turn": {"max_turn_time_s": 1.0, "min_turn_angle_deg": 90},
}

def _runs(mask, min_len):
    """(start, end) inclusive index pairs of True runs at least min_len long."""
    out, start = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out

def frame_phases(o, d, s, rules=DEFAULT_RULES):
    """Boolean arrays: is each frame a backpedal frame / a run frame?"""
    gap = np.abs(wrap180(o - d))
    vx = s * np.sin(np.deg2rad(d))                   # downfield velocity
    off_downfield = np.abs(wrap180(d - 90))
    bp, rn = rules["backpedal"], rules["run"]
    back = ((gap >= bp["min_o_dir_gap_deg"]) & (s >= bp["min_speed_yds"])
            & (s <= bp.get("max_speed_yds", np.inf))
            & (vx >= bp.get("min_downfield_yds", -np.inf))
            & (off_downfield < bp.get("max_dir_off_downfield_deg", 90)))
    run = ((gap <= rn["max_o_dir_gap_deg"]) & (s >= rn["min_speed_yds"])
           & (vx >= rn.get("min_downfield_yds", -np.inf))
           & (off_downfield < rn.get("max_dir_off_downfield_deg", 90)))
    return back, run

def detect_play(o, d, s, y, rules=DEFAULT_RULES, hz: float = 10.0) -> list[dict]:
    """All flips in one player-play. Arrays are per frame, in time order."""
    o, d, s, y = (np.asarray(v, dtype=float) for v in (o, d, s, y))
    back, run = frame_phases(o, d, s, rules)
    runs = _runs(run, rules["run"]["min_frames"])
    max_gap = int(round(rules["turn"]["max_turn_time_s"] * hz))
    vx = s * np.sin(np.deg2rad(d))                     # downfield velocity, yd/s
    pad = int(round(0.5 * hz))                         # 0.5 s each side of the turn
    flips = []
    for _, b_end in _runs(back, rules["backpedal"]["min_frames"]):
        nxt = [r for r in runs if b_end < r[0] <= b_end + max_gap]
        if not nxt:
            continue
        r_start = nxt[0][0]
        seg = unwrap_deg(o[b_end:r_start + 1])
        turn = seg[-1] - seg[0]                        # signed, deg
        if abs(turn) < rules["turn"]["min_turn_angle_deg"]:
            continue
        # Facing -x (270) and turning clockwise (+) passes through 0 = +y.
        via_pos_y = turn > 0
        on_pos_y_half = y[b_end] > FIELD_MID_Y
        flips.append({
            "start_frame": b_end, "end_frame": r_start,
            "turn_time_s": (r_start - b_end) / hz,
            "turn_angle_deg": turn,
            "speed_start": s[b_end],
            "vx_before": vx[max(0, b_end - pad):b_end + 1].max(),
            "vx_lost": vx[max(0, b_end - pad):b_end + 1].max()
                       - vx[max(0, b_end - pad):r_start + pad + 1].min(),
            "vx_1s": vx[b_end + int(hz)] if b_end + int(hz) < len(vx) else np.nan,
            "turn_side": "sideline" if via_pos_y == on_pos_y_half else "field",
        })
    return flips

def detect_flips(df, rules=DEFAULT_RULES):
    """One row per detected flip across all player-plays in df."""
    rows = []
    for key, g in df.groupby(KEY, sort=False):
        fr = g.frame_id.values
        win = rules.get("window")
        if win is not None:
            is_snap = g["event"].eq("ball_snap").to_numpy() if "event" in g else np.zeros(len(g), bool)
            snap = fr[is_snap][0] if is_snap.any() else fr.min()
            lo, hi = snap + win["min_after_snap_frames"], snap + win["max_after_snap_frames"]
        flips = detect_play(g.o_s.values, g.dir_s.values, g.s_s.values, g.y.values, rules)
        if win is not None:
            flips = [f for f in flips if lo <= fr[f["start_frame"]] <= hi]
        for n, f in enumerate(flips):
            f.update(dict(zip(KEY, key)), flip_num=n,
                     start_frame=int(fr[f["start_frame"]]),
                     end_frame=int(fr[f["end_frame"]]))
            rows.append(f)
    cols = KEY + ["flip_num", "start_frame", "end_frame", "turn_time_s", "turn_angle_deg",
                  "speed_start", "vx_before", "vx_lost", "vx_1s", "turn_side"]
    return pd.DataFrame(rows, columns=cols)