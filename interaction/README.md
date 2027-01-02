# Does a good break matter more when routes look alike?

This is the project's main test. **BER** scores how a receiver breaks (turns) on a route. Higher means the kind of break that went with more separation from the defender. **RSCR** scores how similar the receiver's routes look before the break. The theory is that a good break helps more when the defender cannot tell the routes apart. If so, the effect of BER should grow as RSCR rises. That growth is the **BER x RSCR interaction**.

Current numbers are in [RESULTS.md](RESULTS.md), which the command below regenerates.

## Run it

```sh
python -m interaction
python -m unittest tests.test_interaction
```

Run from the repository root with the README environment plus matplotlib. It needs the competition CSVs and the saved outputs of `expected_separation.py all`, `ber` and `ber.validate`. It retrains nothing. RSCR is recalculated from the current code, so rerun after any RSCR change.

## Design

- **Outcome.** Adjusted separation in yards, one row per receiver and play.
- **Receivers.** Estimates use the 57 training receivers with their held-out BER. The 12 validation receivers are a separate check. Test receivers are never passed to the analysis.
- **Centering.** Each rating becomes SDs from the training average for its route before the two are multiplied. The existing `BER_x_RSCR` column multiplies uncentered scores, which makes it nearly a copy of RSCR, so it is not used.
- **Main model.** Separation on BER, RSCR and their product, with route, season, all eight coverages, height, weight, 40-yard dash, shuttle and three-cone. Missing drills take the training mean. About 64% of receiver-routes lack a shuttle or three-cone time.
- **Uncertainty.** Plays by one receiver are not independent. Intervals are clustered by receiver, and p-values come from a wild cluster bootstrap that treats each receiver as one unit.
- **More is not assumed better.** Squared RSCR terms and a split into thirds check whether the benefit levels off or reverses.
- **Coverage.** Each of the eight labels has its own slopes, tested jointly. PREVENT is fitted but not reported because it has too few plays. Pooled man against pooled zone is a second, better-powered comparison.

The main model and the checks were chosen before seeing any estimate. Everything after the main interaction is exploratory and not corrected for multiple comparisons.

## Limits

- Ratings are treated as exact. They come from one or two Combine attempts, and that noise usually pulls an interaction toward zero. The intervals do not include it.
- An unclear result does not show that disguise is irrelevant. RSCR measures similar stems in drills without a defender, not whether anyone was fooled.
- BER was designed on these same training receivers. Its scores are held out, but the choice of its ingredients was not.
- Results are associations, not effects of coaching a receiver to change.
