import numpy as np
from hipflip.detect import detect_play

def _series(*segments):
    """Concatenate (n_frames, o_start, o_end, dir, speed) segments."""
    o, d, s = [], [], []
    for n, o0, o1, d0, s0 in segments:
        o += list(np.linspace(o0, o1, n)); d += [d0] * n; s += [s0] * n
    y = [20.0] * len(o)
    return np.array(o) % 360, np.array(d), np.array(s), np.array(y)

def test_backpedal_turn_sprint_detected_once():
    # 6 frames backpedal, 3-frame turn, 6 frames sprint downfield
    o, d, s, y = _series((6, 270, 270, 90, 2.0), (3, 330, 390, 90, 1.5), (6, 90, 90, 90, 5.0))
    flips = detect_play(o, d, s, y)
    assert len(flips) == 1
    f = flips[0]
    assert f["start_frame"] == 5 and f["end_frame"] == 9
    assert f["turn_time_s"] == 0.4 and f["turn_angle_deg"] == 180

def test_side_shuffle_not_detected():
    # Facing the QB and shuffling sideways (dir 0 = +y)
    o, d, s, y = _series((15, 270, 270, 0, 2.5))
    assert detect_play(o, d, s, y) == []

def test_backpedal_without_turn_not_detected():
    o, d, s, y = _series((15, 270, 270, 90, 2.0))
    assert detect_play(o, d, s, y) == []

def test_turn_side():
    # DB on the low-y half turning through 180 (-y) opens to the sideline
    o, d, s, y = _series((6, 270, 270, 90, 2.0), (3, 210, 150, 90, 1.5), (6, 90, 90, 90, 5.0))
    assert detect_play(o, d, s, y)[0]["turn_side"] == "sideline"
    
def test_turn_cost():
    # backpedal at 2 yd/s downfield, turn where downfield speed drops to 0.5, then sprint at 5
    o, d, s, y = _series((6, 270, 270, 90, 2.0), (3, 330, 390, 90, 0.5), (12, 90, 90, 90, 5.0))
    f = detect_play(o, d, s, y)[0]
    assert np.isclose(f["vx_before"], 2.0)
    assert np.isclose(f["vx_lost"], 1.5)      # 2.0 -> 0.5
    assert np.isclose(f["vx_1s"], 5.0)        # 10 frames after the flip starts