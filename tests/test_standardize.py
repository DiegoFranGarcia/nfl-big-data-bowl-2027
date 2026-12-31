import pandas as pd
from hipflip.standardize import standardize, play_directions

def _trk():
    return pd.DataFrame({"game_id": [1, 2], "play_id": [1, 1],
                         "x": [50.0, 50.0], "y": [20.0, 20.0],
                         "o": [350.0, 350.0], "dir": [90.0, 90.0]})

def _dirs():
    return pd.DataFrame({"game_id": [1, 2], "play_id": [1, 1],
                         "play_direction": ["right", "left"]})

def test_right_unchanged():
    r = standardize(_trk(), _dirs()).iloc[0]
    assert (r.x, r.y, r.o, r.dir) == (50.0, 20.0, 350.0, 90.0)

def test_left_rotated():
    r = standardize(_trk(), _dirs()).iloc[1]
    assert r.x == 70.0 and abs(r.y - 33.3) < 1e-9
    assert r.o == 170.0 and r.dir == 270.0

def test_twice_is_identity():
    once = standardize(_trk(), _dirs()).drop(columns=["play_direction", "was_left"])
    twice = standardize(once, _dirs())
    pd.testing.assert_frame_equal(twice[["x", "y", "o", "dir"]], _trk()[["x", "y", "o", "dir"]])

def test_missing_direction_dropped():
    pp = pd.DataFrame({"game_id": [1, 2], "play_id": [1, 1],
                       "play_direction": ["right", None]})
    assert len(standardize(_trk(), play_directions(pp))) == 1