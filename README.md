# Big Data Bowl 2027 · Receiver separation

We study how receiver break efficiency (BER) and route stem consistency (RSCR) relate to NFL separation. The first step estimates expected separation from play context, keeping both Combine ratings out of the prediction.

**Adjusted separation = observed separation at the throw − expected separation**, in yards. A value of +0.8 means the receiver had 0.8 yards more separation than the model predicted. The residual can still reflect unmeasured context and noise.

## Project layout

Run commands from the repository root. Each package has a distinct role.

| Package | Purpose | Command |
| --- | --- | --- |
| [segmentation](segmentation/) | Identify stems, breaks and exits | `python -m segmentation.visualize_segmentation` |
| [separation](separation/) | Estimate expected separation and compute residuals | `python expected_separation.py all` |
| [ber](ber/) | Score break efficiency | `python -m ber` |
| [rscr](rscr/calc_rscr.py) | Score route stem consistency | `python -m rscr` |

Run RSCR with `python -m rscr` and import the combined table with `from rscr.calc_rscr import df_final`.

## Separation-based BER

Run `python -m ber` from the repository root with the environment below. Scoring requires only combine_tracking.csv and players.csv. It uses frozen route-specific coefficients learned from training NFL adjusted separation. Each player's inputs come exclusively from Combine tracking. The index has training mean 100 and SD 15. Higher scores predict more adjusted separation for that route. They do not establish better technique.

- [Formulas and units](ber/FORMULAS.md) and [frozen parameters](ber/models.json)
- [Attempt measurements](ber/features.py) and [receiver scoring](ber/score.py)
- [Training cross-validation](outputs/ber/metrics.csv) and [empirical Bayes summaries](separation/empirical_bayes/README.md)

Local reports appear in `outputs/ber/`. Open `BER_screened.csv` for the provisional table, `BER_ratings.csv` for all scores, `BER_details.csv` for inputs and both scores, or `review.csv` for flagged rows. The screen recomputes scores without attempts whose peak speed throughout the break is below 1 yd/s. It withholds scores with no remaining attempt or an input over four training SDs from the mean. Blanks are missing, never zero.

### Final analysis table

Run `python data_prep.py --export-final` after generating the separation splits and screened BER cross-validation outputs. This writes the local `outputs/ber/df_final.csv`. The equivalent Python interface is `from data_prep import df_final, df_train, df_val, df_test`. These load lazily so upstream model training still works before predictions exist. The previous receiver-route-coverage summary is now `df_summary`.

Each row in `df_final` represents one eligible receiver and route across all available regular seasons, keyed by `nfl_id` and `route_ran`. There are 230 rows for 82 receivers. The training, validation and test subsets contain 160, 35 and 35 rows respectively. The table includes screened BER, component means, Combine controls, n_plays, n_games and play-weighted averages of actual, expected and adjusted separation. A game may count for more than one route.

Training BER and adjusted separation use the same eligible held-out repeats per play. Validation and test use the frozen training model. `ber_repeats` counts cross-validation repeats only. Do not use outcome summaries to predict those same outcomes. Missing controls stay blank.

For coverage or hierarchical analysis, use `from data_prep import build_analysis_plays` and call `build_analysis_plays()` or `build_analysis_plays(rscr_dataframe)`. It reconstructs the 9,174 eligible receiver-plays in memory from the source data and saved predictions. No duplicate play-level CSV is required. The coverage cache is rebuilt in memory if absent. Regenerate it with `python -m ber.coverage` after changing folds. Use `adjusted_separation` as the play outcome, account for repeated receivers and refit supervised scores within any new evaluation folds.

## Route-specific RSCR

Run `python -m rscr` to print the standings and write local `outputs/rscr/ratings.csv` and `outputs/rscr/standings.csv`. The ratings include Go for comparison. The NFL standings include Slant, Out and Hitch. Computing these scores does not require saved BER validation results.

An attempt needs at least five moving stem frames (half a second) to count. The typical slant stem is only about one yard long, so this withholds the slant RSCR for 40 of 82 receivers. Their slant rows stay in the output with a blank RSCR and zero pairs. Slants that remain still have short stems, so read their scores cautiously.

After generating the separation and BER validation outputs, use `from rscr.calc_rscr import df_final` for the combined table with pair counts. The plain `data_prep.df_final` keeps RSCR empty. To export a combined table, run `python data_prep.py --export-final --rscr outputs/rscr/ratings.csv`.

For play-level analysis, pass `ratings.reset_index()` from `rscr.calc_rscr` to `build_analysis_plays`. The join uses `nfl_id` and `route_ran`. Inputs without a route column must have one score per receiver. Duplicate keys fail. Unmatched RSCR values and their `BER_x_RSCR` products stay missing.

### Data frames for RSCR

`data_prep.py` preserves `df_stems` including Go. Each attempt in `df_wr` has the break components. `player_combine` has one row per receiver and route. Both `df_plays` and `df_summary` already include those measurements, `BER`, `BER_screened`, `ber_status` and `ber_predicted_yards`. Pair `BER_screened` with `ber_predicted_yards`. Both are missing when the score is withheld. The original `BER`, `ber_predicted_yards_raw`, `ber_max_abs_z` and component columns retain the raw measurements. Use `ber_max_abs_z_screened` for the range check after removing low-speed attempts. Use a many-to-one merge on receiver and route for RSCR.

**Avoid leakage.** These frozen BER values include fitted scores for training receivers. For development comparisons use `python -m ber.validate` after training expected separation. It regenerates `outputs/ber/training_oof.csv` with held-out predictions passing the four-SD check against each fold's training receivers. Rejected predictions go to `training_oof_excluded.csv`. Within each route every receiver has total weight one, divided evenly among their eligible repeats. Each repeat uses the receiver's mean adjusted separation across plays. Match outcomes and predictions within repeat. Refit both metrics inside folds when evaluating the joint model. The two repeated five-fold runs are exploratory because the development receivers informed feature selection.

To check the saved coefficients, `python -m ber.fit` writes a separate training refit to `outputs/ber/refit.json`. It leaves the frozen model unchanged.

## Review the model

| File | What to look for |
| --- | --- |
| [Project specification](docs/PROJECT_SPEC.md) | Research question and downstream analysis |
| [Data preparation](data_prep.py) | Route mapping, Combine measurements and receiver splits |
| [Route segmentation](segmentation/route_segmentation.py) | Inspect training routes with `python3 -m segmentation.visualize_segmentation` (requires matplotlib). |
| [Model](separation/model.py) | Nine features, CatBoost settings, shared-play exclusions and five-fold cross-validation |
| [Validation](separation/validate.py) and [test evaluation](separation/evaluate.py) | Baseline comparisons and calibration |
| [Output loader](separation_outputs.py) | Reuse saved predictions without retraining |

On 1,327 held-out observations from 13 receivers, CatBoost achieved 1.827 yards RMSE, 1.387 yards MAE and 0.176 R². Linear regression achieved 1.855 yards RMSE and the training mean achieved 2.013. The test set has already been evaluated. Keep test results out of model selection.

## Review saved results

Start with [test metrics](outputs/separation/test_metrics.csv) for the final comparison. Check calibration by [route](outputs/separation/test_route_ran.csv) and [coverage](outputs/separation/test_team_coverage_type.csv).

Earlier stages include [training metrics](outputs/separation/metrics.csv), [validation metrics](outputs/separation/validation_metrics.csv), [feature comparisons](outputs/separation/features.csv) and the [hyperparameter search](outputs/separation/tuning/search.csv).

## Reproduce the analysis

Run from the repository root. Place the competition files `combine_tracking.csv`, `combine_results.csv`, `player_play.csv`, `games.csv` and `players.csv` in `nfl-big-data-bowl-2027/`. Git tracks aggregate reports and the frozen BER model. Player-level files stay local. Run the pipeline locally to generate the model and play-level predictions.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-separation.txt
python expected_separation.py all
python -m ber
python -m ber.validate
python -m ber.coverage
python -m rscr
python data_prep.py --export-final --rscr outputs/rscr/ratings.csv
python -m unittest discover -s tests
```

Tested with Python 3.12. For training only, run `python expected_separation.py`. The separate `validate` and `test` stages require earlier stages in order. Running a stage overwrites its local outputs in `outputs/separation/`. The optional route browser also requires matplotlib.

## Use the predictions

```python
from separation_outputs import load_separation

plays = load_separation()  # defaults to train
by_route = plays.groupby(["nfl_id", "route_ran"], as_index=False).agg(
    avg_adjusted_separation=("adjusted_separation", "mean"),
    route_count=("adjusted_separation", "size"),
)
```

Each row represents one receiver on one play. Join using `game_id`, `play_id` and `nfl_id`. For season, receiver name and Combine features, pass `plays=df_plays` from `data_prep`. This includes BER automatically. Join RSCR by receiver and route and check missing ratings.

| Split | File | Rows | Receivers |
| --- | --- | ---: | ---: |
| train | train_oof.csv | 6,389 | 57 |
| validation | validation.csv | 1,632 | 12 |
| test | test.csv | 1,327 | 13 |

The 9,506 matched rows include 158 training rows sharing plays with held-out receivers. Excluding those leaves 9,348 scored rows. Training predictions come from folds that exclude the receiver and any shared plays. Use these predictions for training analyses. The saved `training_only.cbm` is for unseen receivers.

## Optional experiments

Run after training. These commands write separate reports and leave the primary model unchanged.

- `python -m separation.experiments.features` compares feature sets, including dropback timing.
- `python -m separation.experiments.prevent` checks sensitivity to removing PREVENT on identical evaluation rows.
- `python -m separation.experiments.tune` searches 130 configurations using the current nine features. The original search used five features before adding down, yards to go, formation and field position.
