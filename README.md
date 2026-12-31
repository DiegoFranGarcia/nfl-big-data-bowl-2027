# Hip flips: rookie DB turn speed from tracking (NFL Big Data Bowl 2027)

Code for my Big Data Bowl 2027 write-up. I detect the **hip flip**, the moment a defensive back turns out of the backpedal to run with a receiver, in 2023–2025 game tracking of rookie DBs. Then I ask three questions, each written down with a pass/fail target before I looked at outcomes:

- **H1.** Can tracking find hip flips the way a person would? *Partly:* holdout precision 0.85, recall 0.71, below the 0.90 / 0.90 target.
- **H2.** Do slower flips go with more receiver separation? *Yes, play by play:* +0.16 yd per extra 0.1 s over a fixed 3.2 s window (95% CI 0.06–0.26), +0.24 yd with the pre-registered window (0.16–0.32). As a player rating, turn speed is only weakly stable (split-half r = 0.35).
- **H3.** Does combine tracking of the 90° backpedal drill predict game turn speed? *No:* r = +0.15 across 51 DBs, no better than the 40. Five more combine measures also fail.

All results are associations, not causes. The full plan and every later change, with dates and reasons, are in [HYPOTHESES.md](HYPOTHESES.md).

## Setup

Python 3.12.

```
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy pyarrow scipy statsmodels matplotlib pyyaml pytest
export PYTHONPATH=src   # so scripts can import hipflip
```

`ffmpeg` is needed only for the video (`hipflip_fast_vs_slow.mp4`).

## Data

`data/` is not in the repo. Put the Big Data Bowl 2027 CSVs from Kaggle in `data/raw/`:

`game_tracking_2023.csv`, `game_tracking_2024.csv`, `game_tracking_2025.csv`, `player_play.csv`, `games.csv`, `players.csv`, `combine_results.csv`, `combine_tracking.csv`, `player_career_successes.csv`

Every script then reads from `data/interim/` and `data/processed/`, which the pipeline creates.

## Run order

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `csv_to_parquet.py` | Converts the raw CSVs once | `data/interim/*.parquet` |
| 2 | `audit_tracking.py 2024` | Optional data audit, one season | prints (see `reports/data_audit.md`) |
| 3 | `make_label_sample.py` | Filters rookie-DB dropback snaps, standardizes, cleans, draws the 200-snap labeling sample | `clean_{season}.parquet`, `data/labels/` |
| 4 | `animate_labels.py` | One GIF per labeling snap | `data/labels/gifs/` |
| 5 | `build_flips.py` | Runs the frozen v1 detector (`config/rules_v1.yaml`) | `flips_v1.parquet`, `snaps_v1.parquet` |
| 6 | `build_h2_sample.py` | Matches each flip to the nearest tracked WR within 5 yd and measures separation gained | `h2_sample.parquet` |
| 7 | `fit_h2.py` | H2 model: separation gained vs turn time | prints |
| 8 | `h2_stability.py` | Split-half stability and the 3 / 7 / 10 yd cutoff checks | prints |
| 9 | `flip_score.py` | Context-adjusted player score | `flip_score.parquet` |
| 10 | `h2_also_report.py` | Score vs a 40 + average-speed baseline, and vs career snaps | prints |
| 11 | `combine_breaks.py` | Times the break in the combine 90° drill from path and speed | `combine_breaks.parquet` |
| 12 | `fit_h3.py` | H3: combine break vs game score, compared with the 40 | prints |
| 13 | `fit_h3_sep.py` | Drill and 40 vs separation allowed | prints |
| 14 | `fit_h3_explore.py` | Five more combine measures, fixed before running | prints |
| 15 | `make_figures.py` | Figures 1, 3, 4, 5, 6 of the write-up | `figures/` |
| 16 | `fast_vs_slow.py` | Figure 2 (Brian Branch, quick vs slow flip) and the video. `NOANIM=1` skips the video | `figures/` |

Run each as `python scripts/<name>.py` from the repo root. Tests: `pytest`.

H1 precision and recall come from `src/hipflip/validate.py`, scored against the labels in `data/labels/` (not in the repo, since `data/` is ignored).

## Write-up figures

The file names don't match the write-up numbers, because the order changed while writing.

| Write-up | File |
|---|---|
| Figure 1 | `fig1_hip_flip.png` |
| Figure 2 | `fig6_fast_vs_slow.png` |
| Figure 3 | `fig2_turn_time.png` |
| Figure 4 | `fig3_speed_lost.png` |
| Figure 5 | `fig5_player_scores.png` |
| Figure 6 | `fig4_combine_vs_game.png` |

`fig1_fast_vs_slow.png`, `fig2_separation_vs_turn.png` and `fig5_combine_vs_game.png` are earlier versions and are not used.

## Repository appendix

The write-up cites these scripts for checks it doesn't have room for:

- **Other matchup cutoffs** (3, 7, 10 yd): `h2_stability.py`
- **Stability of the player score**: `h2_stability.py`, `flip_score.py`
- **Baseline and career checks**: `h2_also_report.py`
- **Combine vs separation allowed**: `fit_h3_sep.py`
- **Five extra combine measures**: `fit_h3_explore.py`

## Layout

```
config/     frozen detector rules (v1)
src/hipflip detector, cleaning, standardizing, label scoring
scripts/    pipeline steps above
tests/      unit tests for src/
figures/    write-up figures and video
reports/    data audit
notebooks/  early data exploration
HYPOTHESES.md  pre-registered plan and change log
```

## Disclosures

- The 200 detector labels were drafted from animations by an AI assistant (Claude) and reviewed by me with no changes. They are not independent human labels.
- H1 missed its target and I continued anyway. The player-score stability target also failed.
- The change log was written up between Dec 23 and Dec 31 rather than at each decision.
- I also screened 11 other combine-to-game ideas on 2023 rookies. That was scratch work, so its code is not included.
