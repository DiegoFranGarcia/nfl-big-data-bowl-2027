"""Write-up figures: one script, static PNGs for the Kaggle notebook.

The story, in order:
  fig1_hip_flip.png           what a hip flip looks like: one illustrative rep,
                              top-down, backpedal -> turn -> run, with the receiver
  fig2_turn_time.png          slower turns -> more separation (H2 headline)
  fig3_speed_lost.png         losing downfield speed in the turn -> more separation
  fig4_combine_vs_game.png    neither combine measure predicts game turn speed (H3)
  fig5_player_scores.png      supporting: each DB's game turn speed with its uncertainty

Usage:  python scripts/make_figures.py
Writes  figures/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import statsmodels.formula.api as smf  # noqa: E402
from fit_h2 import FIXED, prepare  # noqa: E402
from build_h2_sample import tracked_wrs  # noqa: E402
from hipflip.io import load_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, FIG = ROOT / "data" / "processed", ROOT / "figures"
KEY = ["game_id", "play_id", "nfl_id"]
BLUE, ORANGE = "#257de0", "#f47230"            # validated categorical slots 1-2
INK, INK2, GRID, WR_GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
MIN_FLIPS = 20

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def headline(fig, title, subtitle, top=0.9, title_y=0.98):
    """Bold title + grey context line(s), left-aligned above the plots."""
    fig.suptitle(title, x=0.02, y=title_y, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, top + 0.005, subtitle, fontsize=9, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0, 1, top))


# ---------------------------------------------------------------- fig 1
def pick_example(d: pd.DataFrame) -> pd.Series:
    """One illustrative flip, to show what the move is (no claim about speed). Rule: a go-route
    flip (any route if fewer than 3) with a starting gap of 1-3 yd and at least 1 s of tracking
    between the snap and the turn (so the backpedal is visible), whose turn time is closest to
    the median turn time of all flips. Returns the flip merged with its start/end frames."""
    flips = pd.read_parquet(PROC / "flips_v1.parquet")
    g = d[d.sep0.between(1.0, 3.0)]
    if g.route_ran.eq("GO").sum() >= 3:
        g = g[g.route_ran.eq("GO")]
    g = g.iloc[(g.turn_time_s - d.turn_time_s.median()).abs().argsort()]
    g = g.merge(flips[KEY + ["flip_num", "start_frame", "end_frame"]], on=KEY + ["flip_num"],
                sort=False)
    clean = {}
    for _, e in g.iterrows():
        season = int(e.season)
        if season not in clean:
            clean[season] = pd.read_parquet(PROC / f"clean_{season}.parquet",
                                            columns=["game_id", "play_id", "nfl_id", "frame_id",
                                                     "event"])
        c = clean[season]
        f = c[(c.game_id == e.game_id) & (c.play_id == e.play_id) & (c.nfl_id == e.nfl_id)]
        snap = f.frame_id[f.event.eq("ball_snap")].min()
        snap = f.frame_id.min() if pd.isna(snap) else snap
        if e.start_frame - snap >= 10:
            return e
    return g.iloc[0]


def fig_one_flip(d: pd.DataFrame) -> None:
    e = pick_example(d)
    pp, players = load_table("player_play"), load_table("players")
    db = pd.read_parquet(PROC / f"clean_{int(e.season)}.parquet")
    db = db[(db.game_id == e.game_id) & (db.play_id == e.play_id) & (db.nfl_id == e.nfl_id)]
    db = db.sort_values("frame_id").reset_index(drop=True)
    s0 = db.index[db.frame_id == e.start_frame][0]
    s1 = db.index[db.frame_id == e.end_frame][0]
    a, b = max(0, s0 - 10), min(len(db) - 1, s1 + 10)            # 1 s before to 1 s after
    db = db.iloc[a:b + 1]
    wr = tracked_wrs(pp[(pp.game_id == e.game_id) & (pp.play_id == e.play_id)], players,
                     int(e.season))
    wr = wr[wr.wr_id == e.wr_id].set_index("time").reindex(db.time)
    x0, y0 = db.x.loc[s0], db.y.loc[s0]                           # origin = flip start
    X, Y = db.x - x0, db.y - y0
    WX, WY = wr.x.to_numpy() - x0, wr.y.to_numpy() - y0

    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.plot(WY, WX, color=WR_GRAY, lw=2, ls="--", zorder=1)
    ax.plot(Y, X, color=BLUE, lw=2, zorder=2)
    turn = (db.index >= s0) & (db.index <= s1)
    ax.plot(Y[turn], X[turn], color=ORANGE, lw=4, solid_capstyle="round", zorder=3)
    for i in db.index[::2]:                                       # body direction every 0.2 s
        o = np.deg2rad(db.o_s.loc[i])
        ax.annotate("", xy=(Y.loc[i] + 0.9 * np.cos(o), X.loc[i] + 0.9 * np.sin(o)),
                    xytext=(Y.loc[i], X.loc[i]),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7),
                    zorder=4)
    # phase labels, placed beside the middle of each phase
    for lo, hi, txt, off in (
            (db.index[0], s0, "1. Backpedal:\nfacing the QB,\nmoving away", (-45, -30)),
            (s0, s1, f"2. Hip flip:\nturns {abs(e.turn_angle_deg):.0f}° in {e.turn_time_s:.1f} s",
             (-60, 15)),
            (s1, db.index[-1], "3. Run:\nfacing downfield\nwith the receiver", (-60, 10))):
        m = (lo + hi) // 2
        ax.annotate(txt, xy=(Y.loc[m], X.loc[m]), xytext=off, textcoords="offset points",
                    ha="right", va="center", fontsize=9.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    k = int(np.flatnonzero(~np.isnan(WX))[0])                    # receiver's first tracked point
    ax.annotate("Receiver", xy=(WY[k], WX[k]), xytext=(8, 0), textcoords="offset points",
                fontsize=9.5, color=INK2, va="center")
    span = max(np.nanmax(np.r_[Y, WY]) - np.nanmin(np.r_[Y, WY]),
               np.nanmax(np.r_[X, WX]) - np.nanmin(np.r_[X, WX])) / 2 + 2.5
    cy, cx = np.nanmean([np.nanmin(np.r_[Y, WY]), np.nanmax(np.r_[Y, WY])]), \
        np.nanmean([np.nanmin(np.r_[X, WX]), np.nanmax(np.r_[X, WX])])
    ax.set_xlim(cy - span - 2, cy + span)
    ax.set_ylim(cx - span, cx + span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Across the field (yd)")
    ax.set_ylabel("Downfield (yd)  ↑")
    handles = [plt.Line2D([], [], color=BLUE, lw=2, label="DB path"),
               plt.Line2D([], [], color=ORANGE, lw=4, label="The hip flip"),
               plt.Line2D([], [], color=WR_GRAY, lw=2, ls="--", label="Receiver path"),
               plt.Line2D([], [], color=INK, lw=0, marker=r"$\rightarrow$", ms=10,
                          label="Way the DB faces")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    headline(fig, "What a hip flip looks like",
             "One regular-season rep, top-down, 1 s before the turn to 1 s after. Illustrative:\n"
             "the go-route flip with turn time closest to the median of all flips "
             "(1 s of backpedal shown).", top=0.88)
    fig.subplots_adjust(bottom=0.17)
    fig.savefig(FIG / "fig1_hip_flip.png")
    plt.close(fig)


# ---------------------------------------------------------------- figs 2-3
def binned_effect(d, x, bins, xlabel, unit, unit_label, title, out):
    """Bin means of separation gained (± 95% CI) with the model's slope through them."""
    d = d.dropna(subset=["sep_gain", x])
    r = smf.ols(f"sep_gain ~ {x} + {FIXED}", d).fit(
        cov_type="cluster", cov_kwds={"groups": d.nfl_id})
    b, se = r.params[x], r.bse[x]
    g = (d.assign(bin=pd.cut(d[x], bins)).groupby("bin", observed=True)
         .agg(t=(x, "mean"), m=("sep_gain", "mean"), s=("sep_gain", "sem"), n=("sep_gain", "size")))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axhline(0, color=INK2, lw=1)
    xs = np.linspace(g.t.min(), g.t.max(), 50)
    line = d.sep_gain.mean() + b * (xs - d[x].mean())
    ax.plot(xs, line, color=ORANGE, lw=2, zorder=2)
    ax.errorbar(g.t, g.m, yerr=1.96 * g.s, fmt="o", ms=8, color=BLUE, ecolor=BLUE,
                elinewidth=2, capsize=0, mec="white", mew=2, zorder=3)
    for t, n in zip(g.t, g.n):
        ax.text(t, -0.19, f"n={n}", transform=ax.get_xaxis_transform(), ha="center",
                fontsize=8.5, color=INK2)
    ax.set_title(f"Model: {unit * b:+.2f} yd of separation per {unit_label} "
                 f"(95% CI {unit * (b - 1.96 * se):+.2f} to {unit * (b + 1.96 * se):+.2f})",
                 loc="left", fontsize=10.5, color=ORANGE, fontweight="bold")
    ax.set_xlabel(xlabel, labelpad=22)
    ax.set_ylabel("Separation gained by the receiver (yd)")
    headline(fig, title, f"{len(d)} regular-season flips by rookie DBs covering a tracked WR "
             "within 5 yd.\nDots: average ± 95% CI. Line: model, after route, coverage, depth, "
             "cushion and WR speed.", top=0.86)
    print(f"{out}: {unit * b:+.2f} (95% CI {unit * (b - 1.96 * se):+.2f} to {unit * (b + 1.96 * se):+.2f})")
    fig.savefig(FIG / out)
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig_combine(score: pd.DataFrame) -> None:
    comb = pd.read_parquet(PROC / "combine_breaks.parquet")
    forty = load_table("combine_results")[["nfl_id", "forty"]]
    d = (score[score.n_flips >= MIN_FLIPS].merge(comb, on="nfl_id").merge(forty, on="nfl_id")
         .dropna(subset=["flip_score_adj", "d90_time_to_drive_s", "forty"]))
    panels = [("d90_time_to_drive_s", "Combine 90° backpedal drill:\nbreak to 5 yd/s (s)", 1.5),
              ("forty", "40-yard dash (s)", None)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, (x, label, xmax) in zip(axes, panels):
        r = np.corrcoef(d[x], d.flip_score_adj)[0, 1]
        rho = d[x].rank().corr(d.flip_score_adj.rank())     # rank version: not driven by outliers
        k, c = np.polyfit(d[x], d.flip_score_adj, 1)         # fit and r use every DB
        shown = d if xmax is None else d[d[x] <= xmax]
        ax.scatter(shown[x], shown.flip_score_adj, s=40, color=BLUE, edgecolor="white", lw=1.5,
                   zorder=3)
        xs = np.linspace(shown[x].min(), shown[x].max(), 20)
        ax.plot(xs, k * xs + c, color=INK2, lw=1.5, ls="--")
        ax.set_title(f"r = {r + 0:+.2f}   rank ρ = {round(rho, 2) + 0:+.2f}", loc="left",
                     fontsize=11, color=INK)
        if len(shown) < len(d):
            ax.text(0.98, 0.98, f"{len(d) - len(shown)} DB off-scale (> {xmax:g} s),\nincluded in r",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Game turn speed vs a typical DB (s)\n← quicker      slower →")
    headline(fig, "No clear link between combine measures and game turn speed",
             f"{len(d)} rookie DBs with ≥{MIN_FLIPS} regular-season flips. Game score adjusts "
             "for alignment, coverage, depth and cushion.", top=0.88)
    fig.savefig(FIG / "fig4_combine_vs_game.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig 5 (supporting)
def fig_players(score: pd.DataFrame) -> None:
    """Each DB's adjusted game turn speed with a 95% interval, ranked quickest (left) to
    slowest (right). Only DBs whose interval excludes 0 are coloured and named."""
    players = load_table("players")[["nfl_id", "display_name", "nfl_position"]]
    d = (score[score.n_flips >= MIN_FLIPS].merge(players, on="nfl_id")
         .sort_values("flip_score_adj").reset_index(drop=True))
    lo = d.flip_score_adj - 1.96 * d.flip_score_se
    hi = d.flip_score_adj + 1.96 * d.flip_score_se
    clear = (lo > 0) | (hi < 0)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    for i in d.index:
        c = BLUE if clear[i] else WR_GRAY
        ax.plot([i, i], [lo[i], hi[i]], color=c, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(i, d.flip_score_adj[i], "o", ms=4.5, color=c, mec="white", mew=1, zorder=3)
    for i in d.index[clear]:                    # name only the clear standouts, above the bar
        ax.annotate(f"{d.display_name[i]} ({d.nfl_position[i]})", xy=(i, hi[i]),
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5, color=INK, rotation=90)
    ax.set_xticks([])
    ax.set_xlim(-1, len(d))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(f"{len(d)} rookie DBs, ranked from quickest (left) to slowest (right)")
    ax.set_ylabel("Turn time vs a typical DB\nin the same spots (s)")
    span = hi.max() - lo.min()
    ax.set_ylim(lo.min() - 0.05 * span, hi.max() + 0.45 * span)   # headroom for names
    headline(fig, f"{int(clear.sum())} of {len(d)} rookie DBs turn clearly faster or slower "
                  "than a typical DB",
             f"Adjusted game turn speed, DBs with ≥{MIN_FLIPS} regular-season flips. Bars: "
             "approximate 95% interval; blue = interval excludes 0.\nAbout "
             f"{0.05 * len(d):.0f} would look clear by chance. Score reliability is about 0.5, "
             "so treat the order as rough.", top=0.84)
    fig.savefig(FIG / "fig5_player_scores.png")
    plt.close(fig)

def main():
    FIG.mkdir(exist_ok=True)
    d = prepare(pd.read_parquet(PROC / "h2_sample.parquet"))
    fig_one_flip(d)
    binned_effect(d, "turn_time_s", [-np.inf, 0.45, 0.75, 1.05, 1.35, 1.75, np.inf],
                  "Hip flip turn time (s)", 0.1, "+0.1 s of turn time",
                  "Slower hip flips go with more receiver separation", "fig2_turn_time.png")
    binned_effect(d, "vx_lost", [-np.inf, 0.5, 1.0, 1.5, 2.0, np.inf],
                  "Downfield speed lost during the turn (yd/s)", 1.0, "+1 yd/s of speed lost",
                  "Losing speed in the turn also goes with more separation", "fig3_speed_lost.png")
    score = pd.read_parquet(PROC / "flip_score.parquet")
    fig_combine(score)
    fig_players(score)
    print(f"Wrote 5 figures to {FIG}")


if __name__ == "__main__":
    main()