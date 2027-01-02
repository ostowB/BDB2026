# Figures

Charts for the writeup and notebook. Regenerate all of them from the repository root:

```sh
python -m pip install matplotlib pillow
python -m visualizations
```

Add words to redraw only some of them, such as `python -m visualizations rscr` or `python -m visualizations 01 05`. Run the pipeline in the [project README](../README.md) first, because the charts read the saved separation and BER results. RSCR is recalculated every time.

| Figure | What it shows | Uses RSCR |
| --- | --- | --- |
| [01_route_guide](figures/01_route_guide.png) | What a slant, out, curl and go look like | No |
| [02_route_phases](figures/02_route_phases.png) | One route split into stem, break and exit, with speed and turning | No |
| [03_combine_to_nfl](figures/03_combine_to_nfl.png) | The same receiver's routes at the Combine and in NFL games | No |
| [04_cohort](figures/04_cohort.png) | How many plays each filter removes | No |
| [05_separation_by_coverage](figures/05_separation_by_coverage.png) | Average separation by route and defensive coverage | No |
| [06_expected_separation_calibration](figures/06_expected_separation_calibration.png) | Whether predicted separation matches actual separation | No |
| [07_ber_vs_separation](figures/07_ber_vs_separation.png) | Break efficiency against separation above expected | No |
| [08_disguise_speed_rscr](figures/08_disguise_speed_rscr.png) | A receiver with similar starts next to one with different starts | **Yes** |
| [09_ber_vs_rscr](figures/09_ber_vs_rscr.png) | Both ratings for every training receiver | **Yes** |
| [10_route_animation](figures/10_route_animation.gif) | Four routes run from the same spot at the same time | No |

## After the RSCR fixes merge

Figures 08 and 09 carry a PRELIMINARY label because they use RSCR from before the bug fixes.

1. Run `python -m rscr` and check that `LOW_RSCR` and `HIGH_RSCR` in [charts.py](charts.py) still sit near the bottom and top for Out and Curl. They did on each fix branch separately. The fixes have not been checked together.
2. Set `RSCR_PRELIMINARY = False` in the same file.
3. Run `python -m visualizations rscr`.

## Limits

- Every receiver drawn belongs to the training split. Figure 04 counts all receivers but shows no outcomes.
- The writeup allows fewer than 10 tables and figures, so it cannot use all of these. The main BER × RSCR result still needs a place.
- The exact definition of `separation_at_pass_forward` is still pending verification in the [project specification](../docs/PROJECT_SPEC.md). Figure 05 calls it the gap between receiver and defender.
- Correlations in figure 07 use one row per receiver, so they differ slightly from `outputs/ber/metrics.csv`, which scores each cross-validation repeat.
