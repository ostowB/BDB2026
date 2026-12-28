# Big Data Bowl 2027 · Receiver separation

We study how receiver break efficiency (BER) and route stem consistency (RSCR) relate to NFL separation. The first step estimates expected separation from play context, keeping both Combine ratings out of the prediction.

**Adjusted separation = observed separation at the throw − expected separation**, in yards. A value of +0.8 means the receiver had 0.8 yards more separation than the model predicted. The residual can still reflect unmeasured context and noise.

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

Run from the repository root. Place the competition files `combine_tracking.csv`, `player_play.csv`, `games.csv` and `players.csv` in `nfl-big-data-bowl-2027/`. Git tracks only the seven aggregate reports above. Run the pipeline locally to generate the model and play-level predictions.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-separation.txt
python expected_separation.py all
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

Each row represents one receiver on one play. Join using `game_id`, `play_id` and `nfl_id`. For season, receiver name and Combine features, pass `plays=df_plays` from `data_prep`. Join BER by receiver and route, and RSCR by receiver. Use many-to-one joins and check missing ratings.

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
