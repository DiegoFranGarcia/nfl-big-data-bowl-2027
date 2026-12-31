import pandas as pd

from hipflip.filter import filter_rookie_db_dropbacks, rookie_db_snaps

GAMES = pd.DataFrame({"game_id": [1, 2], "season": [2024, 2024],
                      "season_type": ["REG", "PRE"]})
PLAYERS = pd.DataFrame({"nfl_id": [10, 11, 12, 13],
                        "nfl_position": ["CB", "CB", "WR", "SS"],
                        "draft_year": [2024, 2023, 2024, 2024]})


def _pp(**over):
    row = dict(game_id=1, play_id=1, nfl_id=10, team_abbr="DAL", possession_team="NYG",
               pass_result="C", down=1, yards_to_go=10, lined_up_position="CB",
               coverage_assignment="MAN", team_coverage_man_zone="MAN_COVERAGE",
               team_coverage_type="COVER_1_MAN", cushion=6.0)
    row.update(over)
    return row


def test_keeps_only_rookie_db_dropbacks_on_defense():
    pp = pd.DataFrame([
        _pp(),                                   # keep
        _pp(nfl_id=11),                          # second-year CB
        _pp(nfl_id=12),                          # WR
        _pp(nfl_id=13, team_abbr="NYG"),         # on the offense
        _pp(play_id=2, pass_result=""),          # run play
        _pp(game_id=2, play_id=3),               # preseason, kept by default
    ])
    snaps = rookie_db_snaps(pp, GAMES, PLAYERS)
    assert sorted(snaps.play_id) == [1, 3]
    assert rookie_db_snaps(pp, GAMES, PLAYERS, ("REG", "POST")).play_id.tolist() == [1]


def test_frame_id_from_time():
    snaps = rookie_db_snaps(pd.DataFrame([_pp()]), GAMES, PLAYERS)
    t = pd.to_datetime(["2024-09-08 13:00:00.2", "2024-09-08 13:00:00.0",
                        "2024-09-08 13:00:00.1"])
    trk = pd.DataFrame({"game_id": 1, "play_id": 1, "nfl_id": [10, 10, 10], "time": t,
                        "x": [3.0, 1.0, 2.0]})
    out = filter_rookie_db_dropbacks(trk, snaps)
    assert out.frame_id.tolist() == [0, 1, 2] and out.x.tolist() == [1, 2, 3]
    assert out.coverage_assignment.eq("MAN").all()