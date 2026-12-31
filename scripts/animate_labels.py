"""Make one GIF per labeling snap so you can fill in label_sheet.csv.

Usage:  python scripts/animate_labels.py            # all 200 snaps
        python scripts/animate_labels.py 1 2 3      # only these label_ids
Writes data/labels/gifs/{label_id:03d}.gif
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from hipflip.angles import wrap180

ROOT = Path(__file__).resolve().parents[1]
LABELS, PROC = ROOT / "data" / "labels", ROOT / "data" / "processed"
ORANGE, BLUE, GREY = "#E8710A", "#1A73E8", "#9AA0A6"


def vec(angle_deg, length):
    r = np.deg2rad(angle_deg)
    return np.sin(r) * length, np.cos(r) * length   # 0 deg = +y, clockwise


def animate(play, label_id, out, fps=5):
    play = play.sort_values("frame_id")
    fr = play.frame_id.to_numpy()
    x, y, s = play.x.to_numpy(), play.y.to_numpy(), play.s_s.to_numpy()
    o, d = play.o_s.to_numpy(), play.dir_s.to_numpy()
    gap = np.abs(wrap180(o - d))
    snap = play.loc[play.event.eq("ball_snap"), "frame_id"]
    snap = int(snap.iloc[0]) if len(snap) else int(fr[0])

    fig, (ax, ts) = plt.subplots(1, 2, figsize=(10, 4.2),
                                 gridspec_kw={"width_ratios": [1, 1.3]})
    pad = 4
    ax.set_xlim(x.min() - pad, x.max() + pad); ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_aspect("equal"); ax.set_xlabel("x (yd)  offense →"); ax.set_ylabel("y (yd)")
    ax.plot(x, y, color=GREY, lw=1)
    dot, = ax.plot([], [], "o", color="black", ms=7)
    arr_o = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5))
    arr_d = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    title = ax.set_title("")

    ts.plot(fr, gap, color=ORANGE)
    ts.set_ylim(0, 185); ts.set_ylabel("o–dir gap (°)"); ts.set_xlabel("frame_id")
    ts.axvline(snap, color=GREY, ls="--", lw=1)
    ts.text(snap, 182, " snap", color=GREY, va="top", fontsize=8)
    ts2 = ts.twinx()
    ts2.plot(fr, s, color=BLUE); ts2.set_ylabel("speed (yd/s)")
    ts2.set_ylim(0, max(8, np.nanmax(s) + 0.5))
    ts.set_xticks(np.arange(fr[0], fr[-1] + 1, 5))
    ts.tick_params(axis="x", labelsize=7)
    ts.grid(axis="x", alpha=0.3)
    cursor = ts.axvline(fr[0], color="black", lw=1.5)
    fig.legend(handles=[plt.Line2D([], [], color=ORANGE, lw=2.5, label="body facing (o)"),
                        plt.Line2D([], [], color=BLUE, lw=2, label="moving (dir), length = speed")],
               loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    def draw(i):
        dot.set_data([x[i]], [y[i]])
        ox, oy = vec(o[i], 3.0)
        dx, dy = vec(d[i], 0.6 * s[i])
        arr_o.set_position((x[i], y[i])); arr_o.xy = (x[i] + ox, y[i] + oy)
        arr_d.set_position((x[i], y[i])); arr_d.xy = (x[i] + dx, y[i] + dy)
        cursor.set_xdata([fr[i], fr[i]])
        title.set_text(f"label {label_id}   frame {fr[i]}   "
                       f"{(fr[i] - snap) / 10:+.1f} s from snap")
        return dot, arr_o, arr_d, cursor, title

    FuncAnimation(fig, draw, frames=len(fr), blit=True).save(
        out, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)


def main(ids):
    sheet = pd.read_csv(LABELS / "label_sheet.csv")
    if ids:
        sheet = sheet[sheet.label_id.isin(ids)]
    out_dir = LABELS / "gifs"
    out_dir.mkdir(parents=True, exist_ok=True)
    seasons = {}
    for row in sheet.itertuples():
        # Jan/Feb games belong to the previous season
        season = int(str(row.game_id)[:4]) - (1 if str(row.game_id)[4:6] in ("01", "02") else 0)
        if season not in seasons:
            seasons[season] = pd.read_parquet(PROC / f"clean_{season}.parquet")
        df = seasons[season]
        play = df[(df.game_id == row.game_id) & (df.play_id == row.play_id)
                  & (df.nfl_id == row.nfl_id)]
        path = out_dir / f"{row.label_id:03d}.gif"
        animate(play, row.label_id, path)
        print(f"wrote {path.name} ({len(play)} frames)")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])