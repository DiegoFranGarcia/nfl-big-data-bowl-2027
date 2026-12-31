import numpy as np
import pandas as pd
from hipflip.angles import wrap180
from hipflip.detect import DEFAULT_RULES, _runs, frame_phases

KEY = ["game_id", "play_id", "nfl_id"]
STRATA = {"detected": 60, "near_miss": 60, "backpedal_only": 40, "no_backpedal": 40}

def assign_strata(df, flips, rules=DEFAULT_RULES, near_window_s=2.5):
    """One row per player-play with its group (see table above)."""
    detected = set(map(tuple, flips[KEY].drop_duplicates().to_numpy()))
    win = int(near_window_s * 10)
    rows = []
    for key, g in df.groupby(KEY, sort=False):
        o, d, s = g.o_s.to_numpy(), g.dir_s.to_numpy(), g.s_s.to_numpy()
        back, _ = frame_phases(o, d, s, rules)
        bps = _runs(back, rules["backpedal"]["min_frames"])
        if key in detected:
            stratum = "detected"
        elif not bps:
            stratum = "no_backpedal"
        else:
            e = bps[0][1]
            sl = slice(e + 1, e + 1 + win)
            turned = ((np.abs(wrap180(o[sl] - d[sl])) < 90) & (s[sl] >= 2.0)
                      & (np.sin(np.deg2rad(d[sl])) > 0))
            stratum = "near_miss" if turned.any() else "backpedal_only"
        rows.append((*key, stratum))
    return pd.DataFrame(rows, columns=KEY + ["stratum"])

def sample_for_labeling(strata, sizes=STRATA, seed=2027):
    """Stratified sample, then a stratified 50/50 tune / held-out split."""
    rng = np.random.default_rng(seed)
    parts = []
    for name, n in sizes.items():
        pool = strata[strata.stratum == name]
        pick = pool.sample(n=min(n, len(pool)), random_state=rng.integers(1e9))
        half = np.arange(len(pick)) % 2 == 0
        parts.append(pick.assign(split=np.where(half, "tune", "holdout")))
    out = pd.concat(parts, ignore_index=True)
    out = out.sample(frac=1, random_state=seed).reset_index(drop=True)
    out.insert(0, "label_id", np.arange(1, len(out) + 1))
    return out

def label_sheet(sample):
    """Blank sheet to fill in. No stratum column, so labeling stays blind."""
    sheet = sample[["label_id"] + KEY + ["split"]].copy()
    sheet["has_flip"] = ""          # y / n / unsure
    sheet["flip_start_frame"] = ""  # last frame facing the QB
    sheet["flip_end_frame"] = ""    # first frame running with hips downfield
    sheet["notes"] = ""
    return sheet

def read_labels(path):
    """Read a filled sheet; keeps y/n rows and drops unsure."""
    lab = pd.read_csv(path)
    lab["has_flip"] = lab["has_flip"].astype(str).str.strip().str.lower()
    return lab[lab.has_flip.isin(["y", "n"])].assign(has_flip=lambda d: d.has_flip.eq("y"))