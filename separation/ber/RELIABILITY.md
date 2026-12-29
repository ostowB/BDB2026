# Can a scout trust a 15-point gap?

**Use BER as a route-specific research measure. A 15-point advantage alone does not establish better NFL separation for an individual.** Out has the most stable rankings across refits overall, Hitch is highly sensitive to the exit frame, and Slant failed to transfer across classes.

Reproduce from the repository root with `python -m separation.ber.reliability` after generating the standard BER and separation outputs including training_oof.csv. The tables below describe the current snapshot. Per-player data stay local under `outputs/ber/audit/`. No NFL test outcomes were used. The signed formulas, detection algorithm, separation predictions and selected terms remain unchanged.

## 1. Measurement decisions

The existing screen applies to all 317 receiver-route rows. Exclude attempts with peak break speed below 1 yd/s, average remaining attempts, then withhold any score with an absolute input z-score above four. These are conservative reporting rules. Extreme measurements may be genuine. Keep the raw observations for research. Use BER_screened for reporting, including its missing values. Use `ber_predicted_yards` with `BER_screened` and `ber_predicted_yards_raw` with raw BER.

| Receiver | Route | Evidence and decision |
|---|---|---|
| Konata Mumpfield | Out | Remove the 0.05-yard turn peaking at 0.50 yd/s. Keep 118.9 from the other rep. |
| Jalen Wayne | Hitch | Withhold. His only break covered 0.07 yards and peaked at 0.70 yd/s. |
| Jayden Reed | Hitch | Withhold. Two-yard bend +6.01 SD. |
| Elijah Higgins | Hitch | Withhold. Bend +4.60 SD. |
| Jaray Jenkins | Hitch | Withhold. Bend +4.44 SD. |
| Andrew Armstrong | Hitch | Withhold. Bend +5.27 SD. |
| Jacob Copeland | Hitch | Withhold. Turn +6.21 SD and bend +4.26 SD across two reps. |
| Ryan Flournoy | Out | Withhold. Duration +4.48 SD and speed retention −7.11 SD. |
| Da'Quan Felton | Slant | Withhold. Acceleration −4.19 SD. |

See flags.csv for the 11 underlying attempts. None of the nine ratings was in its route's training sample.

## 2–3. Individual uncertainty and rankings

Each of 2,000 draws per route resampled training receivers with replacement, retained their games and plays, assigned duplicate clusters distinct IDs, and refit the same hierarchical model and standardization. The ranked cohort stayed fixed. Intervals in ratings.csv are percentile intervals conditional on measured inputs, selected features and saved separation adjustments. They exclude detector error, future game noise and feature selection uncertainty. Rank 1 is best. Top quarter uses the ceiling of cohort size divided by four.

| Route | Rated | Median 95% interval width, points | Median rank interval width | Median Spearman vs original (5th–95th percentiles) |
|---|---:|---:|---:|---:|
| Hitch | 97 | 36.5 | 61 | .819 (.369–.965) |
| Out | 106 | 27.1 | 48 | .926 (.607–.994) |
| Slant | 106 | 32.2 | 72.5 | .943 (−.089–.999) |

A high median rank correlation can hide occasional large reversals, especially on Slant. For every pair within three points of 125 and 110, pairs.csv subtracts scores within the same draw. Median frequencies of staying ahead were 84.3%, 91.9% and 89.1% respectively. Only 4/20 Hitch, 36/170 Out and 0/105 Slant pairs had 95% gap intervals entirely above zero. These pairs share players and were selected by original scores. Treat counts as descriptive. Even a stable score gap does not guarantee a separation advantage.

## 4. Calibration

Estimated change in receiver-average adjusted yards per 15 BER points with 95% bootstrap intervals. Development uses two existing nested out-of-fold runs, splitting each receiver’s unit weight among eligible repeats. Five predictions exceeded four fold-specific SDs, leaving 319 predictions for 160 receiver-route combinations. Validation uses the frozen model on other receivers. Each of 5,000 resamples keeps eligible runs together per receiver and holds predictions fixed. Development informed feature selection. Validation has only 11–12 receivers per route.

| Route | Formula | Development | Validation |
|---|---:|---:|---:|
| Hitch | .140 | .199 (.067, .410) | .067 (.007, .315) |
| Out | .158 | .118 (.004, .202) | −.043 (−.265, .143) |
| Slant | .130 | .078 (−.089, .230) | .367 (−.216, .852) |

Only Hitch increased across all three bands in both samples. Its upper validation band had two receivers. Proportionality remains uncertain. See calibration.csv for intercepts and predicted-yard slopes (ideal 0 and 1 respectively). bands.csv averages repeats per receiver before binning.

## 5. Draft-class transfer

Held-class Pearson correlations. A star means lower receiver-average absolute error than predicting the other two classes' mean of receiver means.

| Route | 2023 | 2024 | 2025 |
|---|---:|---:|---:|
| Hitch | .237 | .034* | .439* |
| Out | .221 | .466* | −.410 |
| Slant | −.097 | −.081 | −.338 |

Each BER refit used only the other two training classes, excluding shared plays. All held receivers were scored for this stress test, including extrapolations. Six of 20 Hitch receivers in 2023 exceeded four SDs under that fold's scaling. See classes.csv and class_predictions.csv. The saved separation adjustments were cross-fitted by receiver, not by year. The feature set also reflects all development classes. This tests BER transfer conditional on those choices. Only the 2025 fold trains exclusively on earlier classes.

## 6. Timing and repeat attempts

Move the start or end one frame earlier or later, one boundary at a time, for every retained rep together. Recompute all terms. Median worst absolute change across four scenarios was 24.1 Hitch, 5.7 Out and 3.0 Slant points. Among 95 Hitch ratings passing all four shifted screens, 81 moved over 15 points at least once. Moving the end earlier changed Hitch by a median absolute 23.8 points, with 18.3 points of median absolute movement in the gain term alone. Component changes can offset each other. See sensitivity.csv for raw stress scores and usability. These scenarios do not estimate the probability of a timing error.

Of 16 Out receivers with two retained reps, seven differed by over 15 points. The median absolute difference was 10.4 points, or 9.3 after excluding one pair with an out-of-range single rep. Only one Hitch and three Slant pairs were available. See repeats.csv. The next priority is independent frame annotation, especially the Hitch endpoint.

## 7. Movement profiles

Compare the highest and lowest quarter by screened score using equal receiver weights and rounding group sizes down. Hitch leaders were slower 0.5 seconds after the break (3.01 vs 3.87 yd/s). Out leaders started the break deeper (7.05 vs 5.61 yards) and turned through a smaller angle (69° vs 86°). Slant leaders started deeper (1.51 vs 0.83 yards) and had a smaller local bend (15.9° vs 21.5°). See movement.csv for all means and available exit counts. Depth and later speed are outside the formulas but share the same tracking frames. These differences describe drill execution and may reflect drill geometry or segmentation. They do not establish superior technique.
