"""Figure 6 + animation: one quick and one slow hip flip by the same DB.
Chosen to show the contrast, not typical flips."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib import animation
from make_figures import (PROC, KEY, BLUE, ORANGE, INK, INK2, WR_GRAY, prepare, headline,
                          tracked_wrs, load_table)

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "figures")
import os
PICKS = [tuple(map(int, p.split(":"))) + (l,) for p, l in zip(os.environ["PICKS"].split(","), ["Quick flip", "Slow flip"])] if "PICKS" in os.environ else [(2023111208, 427, "Quick flip"), (2023122405, 1865, "Slow flip")]
NOANIM = "NOANIM" in os.environ

d = prepare(pd.read_parquet(PROC / "h2_sample.parquet"))
flips = pd.read_parquet(PROC / "flips_v1.parquet")
pp, players = load_table("player_play"), load_table("players")
names = players.set_index("nfl_id").display_name
clean = pd.read_parquet(PROC / "clean_2023.parquet")


def get(game, play):
    e = d[(d.game_id == game) & (d.play_id == play)].iloc[0]
    e = pd.concat([e, flips.merge(e.to_frame().T[KEY + ["flip_num"]].astype(flips[KEY + ["flip_num"]].dtypes),
                                  on=KEY + ["flip_num"]).iloc[0][["start_frame", "end_frame"]]])
    db = clean[(clean.game_id == game) & (clean.play_id == play) & (clean.nfl_id == e.nfl_id)]
    db = db.sort_values("frame_id").reset_index(drop=True)
    snap = db.frame_id[db.event.eq("ball_snap")].min()
    s0 = db.index[db.frame_id == e.start_frame][0]
    s1 = db.index[db.frame_id == e.end_frame][0]
    a = db.index[db.frame_id == snap][0] if not pd.isna(snap) else 0
    b = min(len(db) - 1, s1 + 10)                    # to 1 s after the turn (the outcome window)
    db = db.iloc[a:b + 1]
    wr = tracked_wrs(pp[(pp.game_id == game) & (pp.play_id == play)], players, 2023)
    wr = wr[wr.wr_id == e.wr_id].set_index("time").reindex(db.time)
    return e, db, s0, s1, wr


cases = [get(g, p) + (lab,) for g, p, lab in PICKS]
# common origin: DB position at the snap; downfield up, offense at the bottom
def xy(db, wr):  # noqa
    x0, y0 = db.x.iloc[0], db.y.iloc[0]
    return db.y - y0, db.x - x0, wr.y.to_numpy() - y0, wr.x.to_numpy() - x0

lims = np.array([[np.nanmin(np.r_[a, c]), np.nanmax(np.r_[a, c]), np.nanmin(np.r_[b, w]), np.nanmax(np.r_[b, w])]
                 for e, db, s0, s1, wr, lab in cases for a, b, c, w in [xy(db, wr)]])
xl = (lims[:, 0].min() - 2, lims[:, 1].max() + 2)
yl = (lims[:, 2].min() - 1.5, lims[:, 3].max() + 2.5)


def draw(ax, case, upto=None):
    e, db, s0, s1, wr, lab = case
    X, Y, WX, WY = xy(db, wr)
    n = len(db) if upto is None else upto
    ax.clear()
    ax.plot(WX[:n], WY[:n], color=WR_GRAY, lw=2, ls="--")
    ax.plot(X.iloc[:n], Y.iloc[:n], color=BLUE, lw=2)
    turn = (db.index >= s0) & (db.index <= s1)
    turn[n:] = False
    ax.plot(X[turn], Y[turn], color=ORANGE, lw=4.5, solid_capstyle="round")
    for i in db.index[:n][::3]:
        o = np.deg2rad(db.o_s.loc[i])
        ax.annotate("", xy=(X.loc[i] + 1.4 * np.cos(o), Y.loc[i] + 1.4 * np.sin(o)),
                    xytext=(X.loc[i], Y.loc[i]),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=9))
    j = db.index[n - 1] - db.index[0]
    if not np.isnan(WX[j]):
        ax.plot([X.iloc[j], WX[j]], [Y.iloc[j], WY[j]], color=INK2, lw=0.8, ls=":")
        ax.scatter([WX[j]], [WY[j]], s=40, color=WR_GRAY, zorder=5, edgecolor="white")
    ax.scatter([X.iloc[n - 1]], [Y.iloc[n - 1]], s=40, color=BLUE, zorder=5, edgecolor="white")
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Across the field (yd)")
    ax.set_title(f"{lab}: {e.turn_time_s:.1f} s\nvs {names[e.wr_id]}, {e.route_ran.lower()}\n" + (f"Gap {e.sep0:.1f} yd at the turn, {e.sep1:.1f} yd 1 s after" if upto is None else ""),
                 loc="left", fontsize=10.5, color=INK, fontweight="bold")


fig, axes = plt.subplots(1, 2, figsize=(7.2, 7.0), sharey=True)
for ax, c in zip(axes, cases):
    draw(ax, c)
axes[0].set_ylabel("Downfield from the DB at the snap (yd)  \u2191")
handles = [plt.Line2D([], [], color=BLUE, lw=2, label="DB path"),
           plt.Line2D([], [], color=ORANGE, lw=4, label="The hip flip"),
           plt.Line2D([], [], color=WR_GRAY, lw=2, ls="--", label="Receiver path"),
           plt.Line2D([], [], color=INK, lw=0, marker=r"$\rightarrow$", ms=10, label="Way the DB faces")]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.01))
headline(fig, "Same rookie, two flips: the slow one lets the receiver run free",
         "Brian Branch (DET), 2023 regular season, nearest receiver, snap to 1 s after the turn.\n"
         "Picked to show the contrast, not typical: most slow flips cost little, and the\n"
         "average effect comes from a tail of plays like the right one.",
         top=0.86)
fig.subplots_adjust(bottom=0.13)
fig.savefig(f"{OUT}/fig6_fast_vs_slow.png")
plt.close(fig)
for e, db, s0, s1, wr, lab in cases:
    print(lab, names[e.nfl_id], names[e.wr_id], e.game_id, e.play_id, e.turn_time_s, round(e.sep0, 2), round(e.sep1, 2), len(db))

if NOANIM: sys.exit()
# animation, 10 fps = real time, then hold
fig, axes = plt.subplots(1, 2, figsize=(7.2, 7.0), sharey=True)
N = max(len(c[1]) for c in cases)
def frame(k):
    for ax, c in zip(axes, cases):
        draw(ax, c, upto=min(k + 1, len(c[1])) if k < N else None)
    axes[0].set_ylabel("Downfield from the DB at the snap (yd)  \u2191")
    fig.suptitle("Quick vs slow hip flip (real time)", x=0.02, ha="left", fontweight="bold", color=INK)
anim = animation.FuncAnimation(fig, frame, frames=N + 20, interval=100)
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.subplots_adjust(bottom=0.19, top=0.84)
anim.save(f"{OUT}/hipflip_fast_vs_slow.mp4", writer=animation.FFMpegWriter(fps=10, bitrate=2400), dpi=150)
