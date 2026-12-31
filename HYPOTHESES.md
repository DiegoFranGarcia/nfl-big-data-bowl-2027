# Hypotheses

Committed: 2026-12-12 (set this to the commit date; these are fixed before any outcome is looked at)

**Data:** rookie DBs (CB, FS, SS, DB in the season equal to their `draft_year`) on dropback plays, 2023 to 2025. Per `reports/data_audit.md` that is 114 players and 26,930 tracked coverage snaps. The outcome sample is 11,524 plays where a tracked WR is on the field (9,510 regular season and playoffs).

**The flip:** a backpedal (the DB moves away from the line of scrimmage while facing it, so `o` and `dir` are about 180° apart) followed by a turn and a run (`o` and `dir` within about 45° of each other, with the DB moving downfield). It is measured by start frame, end frame, turn time (s), turn angle (°), speed lost (yd/s), and turn side (toward the sideline or the field). Thresholds are tuned in Phase 1 on labeled plays only.

## H1: Flips can be detected from tracking

- **Claim:** rules on `o`, `dir` and `s` find hip flips the way a human would label them from animation.
- **Test:** hand-label 200 sampled rookie DB coverage snaps. Tune on 100, then score once on the 100 held out. A match is a detected flip whose start is within 0.3 s of the labeled start.
- **Supported if:** precision ≥ 0.90 and recall ≥ 0.90 on the held-out 100.
- **If not:** switch to the `dir`-only fallback (velocity turn plus speed dip) and validate the same way. Do not continue to H2 until the gate passes.

## H2: Faster flips allow less separation

- **Claim:** on plays where the DB covers a tracked WR, a longer turn time (and more speed lost) leads to more separation gained by the receiver.
- **Outcome:** change in DB-to-WR distance from the flip start to 1.0 s after the flip ends (yd).
- **Test:** mixed model of the outcome on turn time, with route, WR speed at flip start, depth, coverage type and cushion at the snap as fixed effects, and DB and WR as random effects. Regular season and playoffs only, since coverage type is blank in preseason.
- **Supported if:** the 95% CI for yards of separation per +0.1 s of turn time is above 0. The per-player score (DB random effect) must also be stable: split-half r ≥ 0.5.
- **Also report:** whether the score adds to a baseline that uses 40 time and average speed alone, and its correlation with `player_career_successes`. A weak link there is acceptable and will be stated.

## H3: The combine backpedal drill predicts the game flip

- **Claim:** turn time measured in the combine backpedal drills predicts a DB's game Hip Flip Score better than the 40-yard dash does.
- **Combine measure:** turn time and speed lost in BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION and BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL. The combine has no `o`, so this uses `dir` only (all 118 DBs, about 3 reps each). Estimates are shrunk toward the mean.
- **Test:** cross-validated R² (leave-one-out) of Hip Flip Score from (a) combine turn time, (b) 40 time, and (c) both. Only DBs with enough game flips for a reliable score are included, with the minimum set by H2's stability analysis.
- **Supported if:** R²(a) > R²(b), with a bootstrap 95% CI for the difference above 0.
- **If not:** report it as a finding ("the combine misses this skill") with the same intervals.

## Fixed in advance

- Preseason plays are used for H1 labeling and detection, but not for H2's coverage-adjusted model.
- Frames flagged by cleaning (one-frame `o` jumps over 90°, `dis` over 1.5 yd, negative `a`) are dropped before any measurement.
- Changes after this commit are logged below with a date and a reason.

## Change log

All rows below were entered on 2026-12-23. Nothing was logged in this file before then. The "Phase" column gives when each decision was actually made, and any decision made after seeing an outcome says so.

| Entered | Phase | Change | Reason |
| --- | --- | --- | --- |
| 2026-12-23 | H1 labeling | The 200 labels were drafted by Claude from animations and reviewed by Diego, with 0 changes. They are not independent human labels. | Saves typing. Disclosed because precision and recall are measured against these labels. |
| 2026-12-23 | H1 tuning | Final v1 rules (`config/rules_v1.yaml`): backpedal = `o`–`dir` gap ≥ 150°, downfield speed ≥ 0.1, speed ≤ 4.5, ≥ 2 frames. Run = gap ≤ 80° (not ~45°), downfield speed ≥ 2.5, ≥ 5 frames. Turn ≤ 2.2 s and ≥ 40°. The flip must start 0–35 frames after the snap. | Tuned on the 100 tune snaps only, as planned. Listed because the run gap differs from the ~45° written above. |
| 2026-12-23 | H1 result | **Gate missed.** Holdout precision 0.85, recall 0.71 (weighted 0.87 / 0.57). The `dir`-only fallback was built and validated as planned. It failed worse: tune 0.52 / 0.54, holdout 0.28 / 0.20. | A flip barely changes running direction, so `dir` alone can't see it. |
| 2026-12-23 | H1 → H2 | **Deviation:** continued to H2 with v1 even though the plan said not to continue until the gate passed. | The fallback was far worse, and v1's precision is high, so detected flips are mostly real. Missed flips (recall 0.71) limit H2 and H3 to detected flips. Stated as a limitation. |
| 2026-12-23 | H2 setup | Speed lost is defined as the drop in downfield speed from 0.5 s before to 0.5 s after the turn (`vx_lost`). | Overall speed drop mixed in sideways movement. |
| 2026-12-23 | H2 setup | Matchup = the nearest tracked WR within 5 yd at the flip start. **The 5 yd cutoff was chosen after a look at 2023 data.** Results are also reported at 3, 7 and 10 yd. | No cutoff was set in advance. The robustness check shows the sign holds at every cutoff. |
| 2026-12-23 | H2 setup | Added a sensitivity check with a fixed 3.2 s outcome window. | The pre-registered window gets longer as turn time gets longer, which could build in part of the effect. |
| 2026-12-23 | H2 | H2's sample is restricted to the regular season only, with playoffs dropped. A code bug (`ne` instead of `eq`) briefly fit preseason and playoff flips (n = 151). Those results were discarded and everything was rerun on regular-season flips. | The Kaggle rules require linking combine tracking to regular-season performance. |
| 2026-12-23 | H2 result | **Partly supported.** Effect: +0.237 yd per +0.1 s (95% CI 0.180–0.293), 565 flips, 49 DBs, 67 WRs. Fixed window +0.162 (0.071–0.253, convergence warning). Speed lost: +0.51 yd per yd/s (0.17–0.85). By cutoff: 3 yd +0.144, 7 yd +0.174, 10 yd +0.094, all CIs above 0. DB and WR variances are estimated at 0. **The stability part failed:** split-half r of the DB separation effect is −0.32. | The effect holds, but the per-player separation score does not. |
| 2026-12-23 | H2 stability | **Added after the stability check failed:** a context-adjusted turn-time score (a per-DB random intercept after alignment, assignment, coverage, depth, time since snap and cushion). Split-half r 0.35 at ≥ 10 flips (reliability 0.51). Raw turn time gives 0.28. Still below 0.5. | To check whether turn speed itself is a trait even if separation isn't. It is a weak trait. Both scores are reported. |
| 2026-12-23 | H2 also-report | The baseline comparison (40 time + average speed) and the correlation with `player_career_successes` have not been run yet. | Still to do. They will be reported, or listed here as dropped with a reason. |
| 2026-12-23 | H3 setup | Minimum game flips set to 20. | H2's stability never reached 0.5, so it couldn't set the minimum as planned. 20 was fixed before the H3 run. |
| 2026-12-23 | H3 setup | Combine measure = the 90° drill only: time from the break (first frame ≥ 20° off the backpedal line for 3 frames) to 5 yd/s. The 45° drill was dropped because its reps agree at r 0.09. The 90° drill has 1 rep per DB, so there was no shrinkage across reps. **The measure was defined after viewing drill paths, and its 2023 correlation (r 0.58, n 17) was seen before the full run.** | Combine tracking has no `o`, and the 45° drill can't time a flip. Disclosed as a peek. |
| 2026-12-23 | H3 result | **Not supported.** 51 DBs. Break r +0.15, 40 r +0.14. LOO R² −0.070 (break) vs −0.068 (40). | Reported as a finding: the combine misses this skill. |
| 2026-12-23 | H3b | **Exploratory, added after H3 came back null:** do combine break time or the 40 predict the separation a DB allows in games? It was stated in chat before its full run but not committed here. Not supported: break +0.045 yd per 0.1 s (−0.012 to +0.101), 40 +0.023 (−0.409 to +0.456). An earlier "the 40 predicts separation" result came from the `ne`/`eq` bug and is retracted. | To check whether the combine links to the game outcome directly, not just through the flip score. |
| 2026-12-23 | Figures | The fig 1 example rule was changed after seeing its output. First rule: the median go-route flip, with slow = 1.4–2.2 s. That picked a slow flip with −0.5 yd. Second rule: slow = 1.6–2.2 s, the closest to the median of all flips at that speed. That also picked a slow flip with no gain (−0.3 yd). Fig 1 is illustrative only and is not used as evidence. | The median slow flip costs little, and the average effect comes from a tail of large losses. Stated in the write-up. |
| 2026-12-31 | H2 speed lost | Interval recomputed with plain regression and DB-clustered errors: +0.51 yd per yd/s (0.03 to 0.99), replacing 0.17 to 0.85. Figures 2 and 3 now use clustered intervals. | The mixed model's DB variance was 0, so its interval ignored repeated flips by the same DB. |
| 2026-12-31 | H2 check (run Dec 26) | Plain regression with DB-clustered errors: main window +0.237 yd per +0.1 s (0.155 to 0.319, n 565), fixed window +0.160 (0.057 to 0.263, n 522). The write-up reports these intervals. | The mixed model's DB variance was 0, so its interval ignored repeated flips by the same DB. |
| 2026-12-31 | H2 also-report | Now run, replacing the "not run yet" row above. The score adds nothing to 40 time + average speed (25 DBs). Career snaps: rho +0.23 (-0.02 to +0.44, 61 DBs). | Pre-registered checks, reported as found. |
| 2026-12-31 | H3 exploratory (fixed and run Dec 26) | Five more combine measures, with expected signs set before running. None passes: speed lost r +0.05 (n 61), turn rate -0.01 (59), backpedal speed -0.18 (61), 3-cone -0.13 (12), shuttle -0.08 (16). All p > 0.15. | To check whether another combine measure links to game turning. |
| 2026-12-31 | Wider search | 11 other combine-to-game ideas in 15 versions, screened on 2023 rookies only. None held up. Scratch code, not saved. | Disclosed so readers know how much was tried. |