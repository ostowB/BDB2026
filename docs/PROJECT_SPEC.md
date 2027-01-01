# The Art of Deception
**NFL Big Data Bowl 2027 · Wide receivers · Research specification v0.3**

> **Current implementation.** We selected [separation-based BER](../separation/ber/FORMULAS.md) as the primary score. The original BER-E proposal and workflow diagram below describe the earlier research plan. For current scoring, validation and RSCR integration, follow the [project README](../README.md). BER is supervised, so estimates of its relationship with NFL outcomes require excluded receivers.

Does a cleaner break translate into more NFL separation when a receiver runs different routes with similar opening movements? Does that relationship vary by coverage?

The contribution is the interaction. A scout comparing two receivers with similar break execution should be able to see whether their early movement profiles add information, how much separation that difference represents in yards, and where the evidence is too thin to distinguish them. No direction of effect is assumed.

## Implementation contract

Use this document for implementation details and [Project_Flowchart.png](Project_Flowchart.png) for the full workflow. Follow AGENTS.md for repository conventions. The research plan extends beyond the current scripts.

- **Required scope** — BER and NFL outcomes use Slant, Out and Curl/Hitch. Go contributes only to RSCR. Keep all eight coverage labels distinct.
- **Unit of analysis** — One NFL receiver-play per `(game_id, play_id, nfl_id)`. Join `BER_E` by `(nfl_id, route_ran)` and `RSCR` by `nfl_id`. Predict `separation_at_pass_forward`.
- **Build order** — Validate inputs and receiver partitions first. Develop BER-E and RSCR independently of NFL outcomes. Prepare NFL context and athletic controls in parallel. Merge once per fold, then run statistical and predictive analyses separately.
- **Provisional decisions** — Validate break thresholds, feature weights, comparable stem pairs and observation windows on development receivers. Document the selected values and exclusions before final testing. BER-O is an optional supervised comparison only.
- **Acceptance checks** — Verify the counts below on the original data before metric filters. Never hard-code sample counts into filtering logic. Fail on duplicate receiver-plays, overlapping receiver partitions or joins that multiply rows.

Each handoff below describes data the next step needs. Keep intermediate tables in memory unless the program needs to save them.

| Owner | Implementation | Ready for handoff when |
|---|---|---|
| Data engineering | Use pandas to prepare tracking frames and scikit-learn to group receivers by ID. | Timestamps are ordered and no WR crosses partitions. |
| BER developer | Use `segment_route(angles, speeds, x, route_ran)` in `segmentation/route_segmentation.py`. Review cuts in `segmentation/visualize_segmentation.py` using Matplotlib. | Annotated attempts support the detector and each eligible WR has one BER-E per qualifying route plus component values. |
| RSCR developer | Use NumPy to compare early movement profiles across the same drill pairs for each WR. | Overlays support the comparison window and each eligible WR has one RSCR plus pair distances. If no pair qualifies, pause the interaction study. |
| NFL developer | Join games, player plays and Combine measurements in pandas. | The regular-season sample reproduces the audit below before rating filters. |
| Integration | Adapt `data_prep.py` to join BER-E by WR and route, then RSCR by WR. | Each WR has one row per play, no joins multiply rows and exclusions are counted. |
| Statistician | Use statsmodels for interaction regressions. | Results show effects in yards, receiver-clustered intervals and where coverage comparisons are supported. |
| ML developer | Use scikit-learn for grouped validation and optional SciPy optimization for BER-O. | Every model uses identical evaluation receivers and training-only transformations. |
| Research lead | Rerun the Kaggle Notebook from raw inputs. | Figures, reported results and competition requirements have been checked. |

For example, a go and a curl can contribute to the same WR's RSCR. Only the curl supplies a cut for BER in that pair. Once the WR meets the full drill requirements, their curl BER-E applies to NFL HITCH plays. Their RSCR applies across all three NFL routes. NFL GO plays are excluded.

## What exists

| File | Reuse | Change before scoring |
|---|---|---|
| segmentation/route_segmentation.py | Three-segment cost minimization with speed, depth, direction and curl endpoint constraints. Returns stem, break and exit frame indices. | Validate boundaries and flag ambiguous turns. An empty break indicates no qualifying cut. |
| data_prep.py | Combine loading and route mapping via `load_combine_attempts()`, attempt features, player/drill means, coverage summaries and seeded 70/15/15 receiver split | Avoid import-time processing. Use actual elapsed time between angle endpoints. Current speed feature is percent change from prior maximum, not retained fraction. Use df_final for receiver-route summaries, df_summary for original coverage cells and build_analysis_plays() for matched play-level models. |
| segmentation/visualize_segmentation.py | Training attempts grouped by player with color-coded segments | Show synchronized speed and heading panels. |

No finished BER composite, RSCR, interaction estimates or predictive validation were found in the scripts. The following audit uses raw CSVs, independent of the scripts' joined table.

## Data audit and population

**Combine scope.** Read `nfl-big-data-bowl-2027/combine_tracking.csv`. Keep PLAYER frames from SKILL_DRILLS_WR. Group by event_id, nfl_id, draft_year, drill_type, drill_name, attempt and entity_type in timestamp order. The source audit confirmed 10 Hz. The four selected routes supply 449 attempts for stem review, including 344 for BER.

| Route | Combine drill | Attempts | BER and NFL outcome | RSCR |
|---|---|---:|---|---|
| Slant | SLANT_ROUTE_LEFT | 110 | SLANT | Yes |
| Out | SPEED_OUT_LEFT (2024), SPEED_OUT_ROUTE_LEFT (2023 and 2025) | 124 | OUT | Yes |
| Curl/Hitch | CURL_ROUTE_RIGHT | 110 | HITCH | Yes |
| Go | GO_ROUTE_RIGHT | 105 | Excluded | Yes |

**NFL sample.** Filter `player_play.csv` to the three NFL routes. Match Combine IDs to players.csv WRs and join games.csv by game_id with `season_type == "REG"`. Of 11,244 regular-season SLANT, OUT and HITCH observations, 9,988 have separation_at_pass_forward and 9,982 also have coverage. Requiring a matching Combine drill for that receiver and route leaves **9,506 plays from 82 WRs** before break and stem quality checks. Keep targeted and untargeted routes. Verify the reference defender, timing and units before interpreting the outcome.

| team_coverage_type | Slant | Out | Curl/Hitch | Plays | Distinct WRs |
|---|---:|---:|---:|---:|---:|
| COVER_0_MAN | 215 | 156 | 162 | 533 | 66 |
| COVER_1_MAN | 646 | 654 | 843 | 2,143 | 76 |
| COVER_2_MAN | 41 | 46 | 38 | 125 | 47 |
| COVER_2_ZONE | 222 | 279 | 607 | 1,108 | 78 |
| COVER_3_ZONE | 518 | 1,025 | 1,629 | 3,172 | 77 |
| COVER_4_ZONE | 276 | 531 | 773 | 1,580 | 75 |
| COVER_6_ZONE | 158 | 258 | 406 | 822 | 70 |
| PREVENT | 11 | 9 | 3 | 23 | 17 |
| **Total** | **2,087** | **2,958** | **4,461** | **9,506** | **82** |

Hold coverage constant by comparing the same team_coverage_type. Keep all eight labels distinct throughout grouping, regression, prediction and reporting. COVER_2_MAN and COVER_2_ZONE are separate levels. Missing coverage is excluded. Team coverage does not identify individual defender assignments.

## Implementation steps

### 1 · Build the audit first

Create a side-effect-free attempt loader and a cohort report. Assert unique frame keys, increasing timestamps, finite movement fields, valid join cardinality and the audit totals above for this snapshot. Record exclusions by year and reason. Reuse the existing 70/15/15 train/validation/test split by unique `nfl_id` with seed 42. Establish membership from matched IDs before any learned preprocessing. Apply the same ID sets to Combine attempts, NFL plays and summaries. The split-specific analysis frames filter `df_final` by split. Use grouped folds within training for tuning, validation WRs for model selection and test WRs once for final prediction evaluation. Keep the test set out of exploratory analysis and inference during development.

### 2 · Establish what can be measured

Plot development attempts by drill and year from motion onset. Translate to a common origin and rotate using the prescribed field axis. Mirror only equivalent sides. Keep absolute speed and timing. Overlay downfield and lateral position, speed, acceleration and wrapped heading. Review starts, releases, early braking and cut depths.

Of the 82 matched WRs, **73 have all four Combine routes**. Evaluate all six pairings among Slant, Out, Curl and Go. Inspect the short Slant stem and left/right alignment before selecting common windows. Go participates only in disguise comparisons. Record why each pair qualifies or fails. Report a pair-specific result if only one qualifies and defer interaction claims if none qualify.

### 3 · Develop two independent measures

**Break Efficiency Rating (BER).** Start with validated single cuts. Separate braking onset from directional onset and end. Mask unreliable low-speed headings, wrap differences into [−180°, 180°), consolidate adjacent peaks and flag weak, truncated or compound cuts. Compare against independently marked development attempts across drills and years. Report missed and false cuts and median absolute boundary errors in frames. Test straight paths, 359° to 1°, stationary noise and double turns.

Extract break duration in seconds, angular velocity in degrees per second, speed retention (exit speed divided by entry speed) and reacceleration after the cut. Calculate angular velocity using wrapped angular differences and elapsed time between the same endpoints. Standardize features within mapped route using training WRs only.

Candidate BER-E uses equal weights on standardized exit/entry speed and negative turn duration after accounting for drill, entry speed and achieved angle. Use fixed local speed windows, reject near-zero denominators and require a plausible completed angle so rounding off a cut earns no advantage. Check feature directions and redundancy on development trajectories before locking. Retain raw angle, duration, speed minimum, retention, angular speed and reacceleration. Average repetitions within each WR and mapped route for the primary BER-E. Compare alternative windows and leave-one-feature-out ratings.

**Route Stem Consistency Rating (RSCR).** Compare different drills from the same receiver over a fixed elapsed-time grid, with a common depth grid as sensitivity. Set horizons from development drills before typical divergence, check for premature cuts and report exclusions. Use only observations available by each horizon. Avoid per-attempt speed scaling or time warping. Compute root mean square differences for aligned position, speed, acceleration and circular heading. Compare deceleration timing using the absolute difference between observed onset times. If braking has not begun by the cutoff, flag the timing as unobserved. Never look ahead to fill it. Average repeat combinations within pair, standardize each distance by pair and channel using training receivers, then negate the equal-weight mean across channels and fixed pairs. Higher means more consistent. Report spatial and movement components separately. Never silently average over different missing pairs.

Keep both ratings independent of NFL outcomes. Retain attempt features, pair distances, counts, quality flags and one BER-E per WR and route and one RSCR per WR. Neither metric measures defender perception directly.

### 4 · Estimate the interaction

Join BER-E by (nfl_id, route_ran) and RSCR by nfl_id, both many-to-one. Treat Curl/Hitch as the project mapping and check depth differences as a limitation. Preserve counts and within-cell variance for receiver × route × coverage summaries. Join `combine_results.csv` by `(nfl_id, draft_year)` using the Combine attempt year. Validate uniqueness and audit missingness in the five athletic controls — `forty`, `combine_height`, `combine_weight`, `short_shuttle` and `three_cone`. Keep rows with missing athletic measurements and fit imputation on training receivers only. Exclude career outcomes and post-play information.

- Describe distributions, missingness, outliers, component correlations and receiver counts by coverage. Within each route, compute Pearson and Spearman correlations across WRs for BER-E versus mean separation, RSCR versus mean separation and BER-E versus RSCR. Use one row per WR per route. A negative rating correlation alone cannot establish a physical trade-off.
- Center and scale ratings on training receivers. Start with categorical route, C(team_coverage_type) using all eight levels, season and the five athletic controls above. Fit additive terms, then **BER-E × RSCR**. Report coefficients, 95% receiver-clustered intervals, model fit and marginal effects in yards. Repeat with equal total weight per receiver.
- To test variation by coverage, fit `separation_at_pass_forward ~ BER_E * RSCR * C(team_coverage_type) + C(route_ran) + C(season) + forty + combine_height + combine_weight + short_shuttle + three_cone` with all lower-order terms. Test the coverage interaction terms jointly and compare slopes within supported rating ranges. Check sensitivity to removing individual WRs. PREVENT has only 23 plays, so avoid strong conclusions there. If detailed interactions prove unstable, retain all eight fixed coverage effects and report a common BER-E × RSCR interaction.
- Show the change associated with one SD higher BER-E at low and high observed RSCR. A steeper positive slope at higher consistency supports complementarity. A flatter positive slope may indicate compensation. Wide intervals leave the question unresolved. Bootstrap whole receivers through metric construction to assess uncertainty. Treat observational results as associations.

### 5 · Validate predictions independently

Predict yards for SLANT, OUT or HITCH under one of the eight exact coverage labels. One-hot encode the fixed coverage categories. Flag predictions for levels absent from a training fold as unsupported. Actual play context is unknown at scouting time. Keep realized throw timing and target status out of prospect predictions. Compare identical receiver folds and rows across mean, route + coverage, traditional athletic controls, each rating separately, both, their interaction and raw movement features. Start with linear regression and ridge regression. Benchmark random forest and XGBoost on the same folds. Select by validation performance.

Fit every learned threshold, imputation, scaling, feature selection and tuning step within each training fold. Optional BER-O learns nonnegative weights summing to one from training separation only. Refit inside every inner fold and cross-fit supervised scores used by downstream models. Keep BER-O out of primary inference. Freeze choices before opening the holdout once.

Report receiver-balanced MAE as the proposed primary prediction measure, plus route-weighted results, RMSE, R², Pearson correlation and paired receiver-bootstrap differences. Report errors and WR counts for all 24 route × coverage cells. Mark empty test cells unavailable. Check draft-year transfer if feasible. Many plays cannot compensate for few independent receivers.

### 6 · Deliver the football argument

Answer whether the skills appear complementary or compensatory, whether that association differs by coverage and whether the ratings improve prospect evaluation beyond athletic tests. Deliver the reproducible Kaggle Notebook, research writeup, visuals and scouting applications.

Plan seven exhibits covering cohort attrition, validated cuts, paired stems, rating reliability, interaction estimates, coverage surfaces and held-out errors. Use continuous ratings for inference and four high/low profiles only as examples. Discuss uncontested drills, prescribed movement, sparse repetitions, measurement error, roster selection, scheme and quarterback timing. If the ratings add little beyond athletic tests, report that result and avoid recommending a scouting adjustment.

## Competition checklist

The [Kaggle submission requirements and judging rubric](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/overview/submission-requirements) give a **January 6, 2027, 23:59 UTC** deadline, subject to updates.

- Explicitly connect Combine sensor tracking to regular-season NFL performance. Tracking is required for scoring. Timing tests alone are insufficient.
- Submit a readable Markdown writeup with embedded visuals and an attached public Kaggle Notebook. Keep most code in the notebook or appendix. Rerun from raw competition inputs before submission.
- Stay within 2,000 words and fewer than 10 tables or figures. Budget 1,800 words and seven combined exhibits to leave room for revisions.
- Football and data science each count for 30%. Show a concrete scouting application, alternative explanations and validation. Writing and visualization each count for 20%. Define ratings in plain language, label units, show uncertainty and use direct labels alongside color.
- **Pending verification.** The [Rules tab](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules) and [data dictionary](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) returned no readable text during review. Confirm eligibility, team limits, external data, licensing and sharing terms before entering or publishing. Verify the outcome definition before interpreting yards. This checklist covers verified submission guidance only.
