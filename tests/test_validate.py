import pandas as pd
from hipflip.validate import match_plays, weighted_scores

def test_match_and_weights():
    labels = pd.DataFrame({"game_id": [1, 1, 1], "play_id": [1, 2, 3], "nfl_id": [9, 9, 9],
                           "has_flip": ["y", "y", "n"], "flip_start_frame": [20, 20, None],
                           "stratum": ["a", "a", "b"]})
    flips = pd.DataFrame({"game_id": [1, 1], "play_id": [1, 2], "nfl_id": [9, 9], "start_frame": [22, 30]})
    m = match_plays(labels, flips)
    assert m.tp.tolist() == [True, False, False]
    assert weighted_scores(m)["precision"] == 0.5
    assert weighted_scores(m, {"a": 10, "b": 5})["precision"] == 0.5