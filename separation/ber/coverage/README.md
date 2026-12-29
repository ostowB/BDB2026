# Does BER matter more against man or zone?

Higher BER was more strongly associated with adjusted separation against zone in all three development samples. The difference was sensitive to how many plays a receiver had in each coverage. We cannot establish a route-specific advantage or a coaching effect.

## Estimated change in adjusted yards per 15 BER points

Each row uses the same receivers on both sides. The gap is man minus zone. A negative gap favors zone. The interval is a paired 95% receiver bootstrap interval.

| Route | WRs | Man | Zone | Gap | Interval |
|---|---:|---:|---:|---:|---:|
| Hitch | 47 | +.030 | +.114 | −.084 | −.301 to +.134 |
| Out | 46 | −.031 | +.161 | −.192 | −.376 to +.072 |
| Slant | 44 | −.027 | +.163 | −.191 | −.434 to +.076 |

No individual gap or difference between routes excludes zero in development. Averaging the three slopes equally is an exploratory follow-up. The mean gap was −.156 yards (−.280 to −.017) with at least one play each, −.080 (−.217 to +.092) with three and −.038 (−.182 to +.132) with five. Raising the minimum changes the receiver sample as well as measurement precision. The validation mean gap was −.243 (−.659 to +.061), with only 9–11 paired receivers per route. Hitch alone had a validation interval just below zero. These are unadjusted exploratory comparisons over previously examined data.

## Design

- Keep the original eight team coverage labels in the expected separation model and the detail table. Pool Cover 0, 1 and 2 Man against Cover 2, 3, 4 and 6 Zone for the primary comparison. PREVENT stays separate. Team coverage cannot confirm an individual defender's assignment.
- Use the existing screened, receiver-held-out BER in development. Rebuild held-play residuals on the corresponding outer folds and verify the receiver means against training_oof.csv. Average repeated observations of each play before counting it. Use frozen training-only scores and residual predictions for validation. The test outcomes remain unused.
- For each route, retain WRs with both coverage families. Regress each receiver's mean man-minus-zone adjusted separation on (BER − 100) / 15 with an intercept. Each WR counts once within a route. This directly tests the difference in slopes. A difference between two correlations does not test the same quantity.
- Draw 10,000 receiver resamples jointly across routes, keeping both coverage means together. Intervals condition on fixed predictions and omit model selection and refit uncertainty. Omitting one receiver at a time checks influence on the fitted slope gap.
- [comparison.csv](comparison.csv) gives play counts, Pearson correlations, slopes, intervals and leave-one-out ranges. [contrasts.csv](contrasts.csv) compares gaps across routes and gives their equal-weight mean. [coverages.csv](coverages.csv) gives descriptive results for individual labels using all eligible receivers with that label. Estimates are suppressed for PREVENT and cells below 10 WRs. These groups can differ in composition.

## Reproduce

From the repository root, with the separation environment active and current training and validation separation outputs, run the following commands.

```sh
python -m separation.ber
python -m separation.ber.validate
python -m separation.ber.coverage
python -m unittest discover -s tests
```

Only the three aggregate tables are intended for Git. Play and receiver data are written under the ignored outputs/ber/coverage directory.
