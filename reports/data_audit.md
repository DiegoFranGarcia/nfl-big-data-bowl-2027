# Data audit (Phase 0)

Audited 2026-12-11 from the Parquet copies in `data/interim/`. The 2023 tracking was checked directly; 2024 and 2025 come from `scripts/audit_tracking.py`, run locally.

## Headline findings

1. **Tracking holds only the 510 players from the 2023 to 2025 draft classes, and it follows each class into later seasons.** 2023 has 156 players (2023 class). 2024 has 318 (146 from 2023, 172 from 2024). 2025 has 448 (125 / 159 / 164). There is no ball and no veterans, so receiver separation exists only when the receiver is also one of these players.
2. **There is no `frameId`.** Frames come from `time`, which runs at a steady 10 Hz in all three seasons (a handful of 200 to 800 ms gaps out of 22.3M frames).
3. **Clips are short.** The median is 0.9 s before the snap and 5.9 s after it, so the backpedal starts almost at the first frame.
4. **Angles follow the NGS convention.** `dir` matches the movement heading with 0° = +y and angles growing clockwise (mean error 1.0°, p95 2.6°). This holds in all three seasons (mean error 0.96 to 1.00°). Both `o` and `dir` take values in [0, 360], with 360 appearing a few times, so wrap them on load.
5. **`play_direction` is reliable.** When it is `right`, the offense gains +6.6 yd in x after the snap; when it is `left`, −6.6 yd.
6. **`coverage_assignment` is blank in preseason** (99.6% of rookie DB dropback snaps) and on about 6% of regular-season snaps.
7. **`o` is noisy.** Frame-to-frame changes have a median of about 2.6° and a p99 of 25 to 28°. One-frame jumps over 90°: 4,182 (2023), 5,478 (2024), 8,642 (2025). These go into the Phase 1 cleaning flag.
8. **Some values are physically impossible.** 2025 has negative `a`, down to −14.4, and an `s` max of 16.88 yd/s (about 34 mph, faster than any NFL player). Elsewhere `a` is a magnitude of at least 0, so 2025 may store signed acceleration, or these may be errors. In 2024 the `dis` max is 16.86 yd in one frame (versus 3.4 and 4.2 in other seasons), which means a position jump, probably at the 800 ms gap. Phase 1 should recompute speed from x and y, or drop those frames.
9. **`time` can load as text.** The first Parquet conversion stored 2024 and 2025 `time` as strings. `csv_to_parquet.py` and `hipflip.io.load_tracking` now always parse it.

## Files

| File | Rows | Key | Missing values / notes |
| --- | --- | --- | --- |
| players | 510 | `nfl_id` (unique) | per draft class 2023: 160, 2024: 177, 2025: 173; positions include CB, FS, SS, DB |
| games | 1,002 | `game_id` (unique) | 2023 to 2025; per season 49 PRE, 272 REG, 13 POST |
| player_play | 314,197 | `game_id, play_id, nfl_id` (unique) | one row per tracked player per play; `play_direction` missing on 50 rows; columns are mostly role-specific, so NAs are expected |
| game_tracking_2023 | 3,665,443 | `game_id, play_id, nfl_id, time` (no duplicates) | only `event` has missing values (93%, as expected) |
| game_tracking_2024 | 7,827,944 | same (no duplicates) | 40,331 plays, 334 games; only `event` has missing values |
| game_tracking_2025 | 11,160,903 | same (no duplicates) | 42,544 plays, 334 games; only `event` has missing values |
| combine_tracking | 463,189 | `event_id, nfl_id, drill_name, attempt, time` | 10 Hz; no `o` column; 32,095 BALL rows with no `nfl_id` |
| combine_results | 510 | `nfl_id` | every player present; for DBs, the forty is missing for 14%, the 3-cone for 80%, and the shuttle for 73% |
| player_career_successes | 510 | `nfl_id` | every player present |

Units: x and y in yards (field 0 to 120 by 0 to 53.3; values run slightly past the edges), s in yd/s, a in yd/s², dis in yards, o and dir in degrees.

Joins: about 1 to 2% of keys appear in only one of `player_play` and tracking (2023: 293 / 449, 2024: 661 / 857, 2025: 796 / 1,191), so use an inner join. A `ball_snap` event is missing for 110, 121 and 485 player-plays.

## Sample: rookie DBs

| Season | Rookie DBs | Defensive snaps | Dropback snaps (tracked) | With coverage_assignment | MAN | Plays vs a rookie WR | Plays vs any tracked WR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023 | 34 | 11,237 | 7,099 (7,095) | 5,128 | 1,294 | 2,423 | 2,420 |
| 2024 | 47 | 19,543 | 12,168 (12,154) | 9,463 | 2,560 | 2,548 | 5,056 |
| 2025 | 33 | 12,536 | 7,683 (7,681) | 6,001 | 1,256 | 1,408 | 4,048 |
| **Total** | **114** | **43,316** | **26,950 (26,930)** | **20,592** | **5,110** | **6,379** | **11,524** |

A dropback is a play where `pass_result` is C, I, IN, S or R. "Rookie" means the game's season equals the player's `draft_year`. The roadmap's figure of about 2,700 rookie DB vs rookie WR plays matches one season. Across all three seasons there are 6,379 such plays. If the receiver can be any tracked WR (including second- and third-year players), there are 11,524 plays, of which 9,510 are regular season or playoffs. The "any tracked WR" count does not yet require that the DB actually covered that WR; Phase 2 will match them.

## Combine tracking

Every one of the 118 DBs in `players.csv` has combine drill tracking. The backpedal drills that matter for H3:

| Drill | DBs |
| --- | --- |
| BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION | 118 |
| BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL | 118 |
| W_DRILL / BOX_DRILL / GAUNTLET | 117 / 118 / 115 |

That gives 353 backpedal reps in total (2023: 104, 2024: 141, 2025: 108), about 3 per player. That is few, so H3 needs shrinkage. The combine has no orientation, so the turn must be measured from `dir` (velocity direction).

## Season comparison (tracking)

| Check | 2023 | 2024 | 2025 |
| --- | --- | --- | --- |
| Rows | 3,665,443 | 7,827,944 | 11,160,903 |
| Plays / games | 31,690 / 333 | 40,331 / 334 | 42,544 / 334 |
| Players tracked | 156 | 318 | 448 |
| Frame interval | 100 ms | 100 ms (1 of 200, 2 of 800) | 100 ms (2 of 200) |
| Median s before / after snap | 0.9 / 5.9 | 1.0 / 5.9 | 1.0 / 5.9 |
| s max (yd/s) | 12.67 | 13.87 | 16.88 |
| a range (yd/s²) | 0 to 18.33 | 0 to 22.02 | **−14.4** to 33.76 |
| dis max (yd) | 3.44 | **16.86** | 4.2 |
| dir vs heading, mean error | 1.00° | 0.96° | 0.99° |
| o jumps over 90° | 4,182 | 5,478 | 8,642 |
| Offense x gain after snap (right / left) | +6.6 / −6.6 | +6.2 / −6.1 | +6.0 / −5.9 |
