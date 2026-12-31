"""Score detected flips against hand labels, weighting the stratified sample
back to the real population of snaps."""
import numpy as np
import pandas as pd

KEY = ["game_id", "play_id", "nfl_id"]

def match_plays(labels, flips, window_frames=3):
    lab = labels.copy()
    lab["true"] = lab["has_flip"].eq("y")
    starts = flips.groupby(KEY)["start_frame"].apply(list).rename("pred_starts")
    lab = lab.merge(starts, left_on=KEY, right_index=True, how="left")
    lab["pred"] = lab["pred_starts"].apply(lambda v: isinstance(v, list) and len(v) > 0)
    def hit(r):
        return bool(r.true and r.pred and any(abs(s - r.flip_start_frame) <= window_frames for s in r.pred_starts))
    lab["tp"] = lab.apply(hit, axis=1)
    return lab

def weighted_scores(m, pool_sizes=None):
    w = np.ones(len(m))
    if pool_sizes is not None:
        sampled = m["stratum"].map(m["stratum"].value_counts())
        w = (m["stratum"].map(pool_sizes) / sampled).to_numpy()
    tp, pred, true = (w * m.tp).sum(), (w * m.pred).sum(), (w * m.true).sum()
    return {"precision": tp / pred if pred else np.nan, "recall": tp / true if true else np.nan,
            "n": len(m), "tp": int(m.tp.sum()), "pred": int(m.pred.sum()), "true": int(m.true.sum())}