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

| Date | Change | Reason |
| --- | --- | --- |
