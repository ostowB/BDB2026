# Do BER and RSCR beat ordinary Combine numbers?

**Not measurably.** Adding both ratings to the 40-yard dash, height and weight changed the typical miss on unseen receivers from 0.468 to 0.466 yards. The 95% interval for that gain, −0.004 to +0.006 yards, includes zero. The Combine numbers did not beat a plain guess either, so this is not a case of the 40 doing the job already.

> These numbers use RSCR as it stood before its five known bugs were fixed. Rerun after the fixes merge.

## Results

We predict each receiver's average adjusted separation on a route: how many more yards of space he had than the play situation would suggest. The miss is the average gap between prediction and truth, and lower is better. A model that learns nothing guesses the route average.

| Information used | Miss, 57 development WRs | Miss, 12 validation WRs |
|---|---:|---:|
| Route average only | 0.467 | 0.420 |
| 40, height, weight | 0.468 | 0.425 |
| BER only | 0.463 | 0.421 |
| RSCR only | 0.467 | 0.420 |
| 40, height, weight + BER | 0.466 | 0.420 |
| 40, height, weight + RSCR | 0.469 | 0.419 |
| 40, height, weight + both | 0.466 | 0.416 |
| The same + BER × RSCR | 0.467 | 0.414 |

- BER alone had the smallest development miss, but its gain over the route average was only 0.004 yards (−0.000 to +0.007) and did not repeat in validation.
- RSCR alone matches the route average exactly because every tuning run chose to ignore it.
- Out routes were the most favorable. BER and RSCR together beat the Combine numbers by 0.010 yards (+0.000 to +0.019). That is one of many comparisons, and the gain is tiny, so treat it as a lead and not a finding.
- Three-cone is missing for 70% of these 69 receivers and the shuttle for 67%. Adding them, with gaps filled by the typical value, did not help. The 40 is missing for 9%.

[metrics.csv](metrics.csv) has every model, including route-specific slopes and the raw movement measurements. [contrasts.csv](contrasts.csv) has the gains and intervals, also by route and for receivers with at least 10 plays on a route.

## How it stays fair

- Development uses the same two rounds of five-fold cross-validation as `ber.validate`. Expected separation, BER weights, RSCR scaling, gap filling and tuning are refitted without the receivers being predicted. Training BER is also cross-fitted, since BER learns from separation.
- The run stops if its refitted BER or outcomes differ from the scores `ber.validate` saved.
- All models are judged on identical receivers and routes. Each receiver counts once. Averages from more plays get more weight in fitting only.
- Intervals resample receivers 10,000 times with predictions held fixed, so they leave out refitting uncertainty.
- **The 13 test receivers are not scored here.** Save them for one final run after the RSCR fixes.

## Limits

- There are few receivers, and many averages rest on a handful of plays. A small real effect could be missed.
- Only ridge regression was tried. The random forest, XGBoost and route-by-coverage error tables in the project specification are not included. Coverage is accounted for through expected separation.
- Receivers missing either rating on a route are left out of that route for every model.

## Reproduce

```sh
python -m combine
```

This needs the competition CSVs and the saved outputs of `expected_separation.py all`, `ber.validate` and `ber.coverage`. The first run retrains the separation model 50 times (about 15 minutes) and saves the result in `outputs/combine/`. Later runs take about 30 seconds and recompute RSCR from the current code, so an RSCR fix needs only this one command.
