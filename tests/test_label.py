import pandas as pd
from hipflip.label import label_sheet, sample_for_labeling

def _strata():
    names = ["detected"] * 10 + ["near_miss"] * 10 + ["backpedal_only"] * 10 + ["no_backpedal"] * 10
    return pd.DataFrame({"game_id": 1, "play_id": range(40), "nfl_id": 7, "stratum": names})

def test_sample_sizes_split_and_reproducible():
    sizes = {"detected": 4, "near_miss": 4, "backpedal_only": 2, "no_backpedal": 2}
    a = sample_for_labeling(_strata(), sizes, seed=1)
    b = sample_for_labeling(_strata(), sizes, seed=1)
    assert len(a) == 12 and a.equals(b)
    assert a.groupby("stratum").size().to_dict() == sizes
    tune = a[a.split == "tune"].groupby("stratum").size().to_dict()
    assert tune == {k: v // 2 for k, v in sizes.items()}

def test_sheet_is_blind():
    sheet = label_sheet(sample_for_labeling(_strata(), {"detected": 2}, seed=1))
    assert "stratum" not in sheet.columns and sheet.has_flip.eq("").all()