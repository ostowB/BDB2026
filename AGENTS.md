# Repository Guidelines

## Project Structure

Run scripts from the repository root. They use relative paths and load data at import time.

- `break_detection.py` groups Combine tracking frames into attempts and detects directional breaks.
- `data_prep.py` computes break features, matches NFL routes, and splits receivers into training, validation, and test sets.
- `phase1_visualization.py` plots a selected attempt with detected break frames highlighted.
- `PROJECT_SPEC.md` describes the research design. Keep `Project_Flowchart.png` consistent when the workflow changes.

Place competition CSVs in `nfl-big-data-bowl-2027/`. Git ignores these files. Keep raw inputs unchanged and avoid committing generated datasets.

## Development Commands

There is no build step. Use a Python 3 virtual environment and install dependencies with `python3 -m pip install numpy pandas scipy matplotlib scikit-learn`.

- `python3 data_prep.py` prints play counts by coverage and route.
- `python3 break_detection.py` plots a cut and reports average cut lengths by drill.
- `python3 phase1_visualization.py` displays a matched receiver's Combine attempt.

## Coding Style

Use four spaces, PEP 8 conventions, `snake_case` for functions and variables, and `UPPER_SNAKE_CASE` for constants. Reuse `BER_ROUTES`, `RSCR_ROUTES`, and `COVERAGE_TYPES` when filtering. Preserve source column names and specify units for derived features. No formatter or linter is configured.

## Testing and Research Checks

No automated suite or coverage threshold is configured. Run the affected scripts and inspect representative trajectories. For new tests, use `tests/test_<module>.py` and run `python3 -m unittest discover -s tests` with standard-library unittest.

- Keep Go exclusive to RSCR. Use Slant, Out, and Curl/Hitch for BER and NFL outcomes.
- Verify all eight coverage types remain distinct. The current snapshot yields 9,506 matched plays across 82 receivers before metric quality checks. Explain any count changes.
- Keep `nfl_id` groups disjoint across splits. Fit learned transformations on training receivers only.

## Commits and Pull Requests

History uses short summaries without a required prefix. Prefer specific subjects such as `Include 2024 speed-out attempts`. In pull requests, describe the research impact, link relevant issues, list checks run, and include before-and-after plots for detection or visualization changes.
