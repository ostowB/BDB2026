# Receiver-level adjusted separation

Use [receiver_routes.csv](results/receiver_routes.csv) for descriptive receiver
summaries. Keep unshrunk outcomes for evaluating BER. The estimated player
differences did not consistently beat a common route average on later games.

## Run

From the repository root with the separation environment active, run
`python -m separation.empirical_bayes`. Run tests with
`python -m unittest discover -s tests`. Requires the competition files and
existing separation train_oof.csv, validation.csv and test.csv. Results are
local and ignored by Git. No changes are made to the upstream files.

## What each row means

Join by nfl_id and route_ran, many plays to one row. All distances are in yards.
The 234 rows cover 162 training, 36 validation and 36 test receiver-route pairs
from 9,348 scored regular-season plays. The upstream pipeline excludes 158
shared-play rows from the 9,506 matched rows. Only the 57 training WRs determine
the fitted parameters. The 12 validation WRs are used for comparisons. The 13
test WRs have descriptive estimates with frozen priors only.

- raw_mean is the average of actual minus expected separation at the throw.
- route_mean is the fitted population center for that route.
- game_weighted_mean accounts for unequal numbers of plays in each game.
- reliability is the weight on game_weighted_mean. The rest goes to route_mean.
- eb_estimate is the resulting estimate of persistent adjusted separation.
- conditional_sd is the model's posterior standard deviation conditional on
  fitted parameters. It excludes uncertainty in the fitted prior and CatBoost.

**Do not feed these full-history estimates into a forecast of the same games.**
They include outcomes for the player being summarized. For new BER experiments,
fit the prior and the separation model inside each training fold.

## Estimator

For each route, model a residual as the sum of a route mean, a receiver effect,
a receiver-game effect and play noise. Assume independent centered Gaussian
effects with variances t, g and e, respectively. This models repeated plays by
the same WR in a game. It does not estimate correlations between different WRs
in the same game. We fit nonnegative variance components using restricted
maximum likelihood in model.py. Zero variance is an allowed boundary solution.

For a game with n plays, its precision is 1/(g + e/n). Average game means
using these precisions. If P is their sum, the receiver weight is tP/(1+tP).
When g is zero this reduces to t/(t + e/N) for N total plays. See
[parameters.csv](results/parameters.csv). Median training weights are 26.2%
for HITCH, 11.3% for OUT and 23.6% for SLANT. These are model-based weights,
not measured forecasting accuracy.

## Validation

Each receiver gets equal total weight across eligible observations. Lower MAE
is better. Outcomes are always unshrunk later-game mean adjusted separation.

| Estimate | Earlier vs later games | Week 9 cutoff |
|---|---:|---:|
| Individual raw mean | 0.6441 | 0.9661 |
| Fitted route mean | 0.4986 | 0.5522 |
| Zero | 0.4958 | 0.5307 |
| Empirical Bayes | 0.4959 | 0.5808 |

[Halves](results/halves_metrics.csv) uses the first half of each validation
receiver's games per route to predict the remainder, with odd games assigned
to the later half. Two single-game pairs are ineligible. The 34 remaining pairs
cover 12 WRs. The saved upstream model can use other players' later games.

[Rolling evaluation](results/rolling_metrics.csv) fits the original CatBoost
settings on training WRs through week 9 in each season, including earlier
seasons. It refits the prior from grouped out-of-fold training residuals.
For validation WRs with history and later games, it forecasts weeks 10 onward
using their history through the cutoff. There are 47 receiver-route-season
observations across 11 WRs. The historical settings and validation receivers
were previously examined. Treat both comparisons as development evidence.

The vs_* columns give paired MAE differences relative to each benchmark.
Negative favors the row method. Bounds are 95% percentile intervals from
10,000 whole-WR resamples conditional on the fitted models. For empirical
Bayes vs the route average, intervals span zero in both checks. With so few
WRs, neither a stable advantage nor equivalence has been established.
