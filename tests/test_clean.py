import numpy as np
import pandas as pd

from hipflip.clean import clean, flag_frames


def _play(o, nfl_id=1, **cols):
    n = len(o)
    base = dict(game_id=1, play_id=1, nfl_id=nfl_id, o=o, dir=[90.0] * n,
                s=[3.0] * n, a=[1.0] * n, dis=[0.3] * n)
    base.update(cols)
    return pd.DataFrame(base)


def test_spike_vs_real_turn():
    spike = flag_frames(_play([270, 270, 100, 270, 270.0]))
    assert spike.o_spike.tolist() == [False, False, True, False, False]
    turn = flag_frames(_play([270, 270, 150, 100, 90.0]))      # turns and stays
    assert not turn.o_spike.any() and turn.o_jump.tolist() == [False, False, True, False, False]


def test_spike_is_repaired_and_smoothing_wraps():
    out = clean(_play([350, 10, 170, 350, 10.0]))
    # the 170 blip is removed; values stay near 0/360, never near 180
    assert np.all(np.abs(((out.o_s + 180) % 360) - 180) < 15)


def test_bad_position_drops_whole_play():
    good = _play([270.0] * 3, nfl_id=1)
    bad = _play([270.0] * 3, nfl_id=2, dis=[0.3, 5.0, 0.3])
    out = clean(pd.concat([good, bad], ignore_index=True))
    assert out.nfl_id.unique().tolist() == [1]
