# Can you trust a receiver's disguise score?

**Not for ranking individual receivers yet.** RSCR measures how alike a receiver's routes look before the cut. Higher means more alike, so better disguised. Two attempts at the same route agree only moderately, the three parts of the score mostly disagree with each other, and the path part partly reflects draft year. Use RSCR to study the whole group and treat single scores as rough.

> These numbers describe RSCR as of commit c06b466, before the fixes for bad recordings, slow starts, short Slant stems, Out stem length and left/right mirroring. Rerun after those merge and update this page.

Run `python -m rscr.reliability` from the repository root. It takes about half a minute, needs only the competition CSVs and prints every table below. Per-player files stay local in `outputs/rscr/audit/`. The checks call the live RSCR code, so they always measure the current version.

One RSCR point is not the same size on every route. The spread between receivers (one standard deviation, SD) is 0.65 for Hitch, 0.95 for Out and 0.49 for Slant.

## 1. Questionable inputs

| Route | Rated | No cut found | Cut at under 1 yd/s | Any part over 4 SD from average | Missing a comparison route | Flagged for any reason |
|---|---:|---:|---:|---:|---:|---:|
| Hitch | 78 | 4 | 0 | 0 | 5 | 8 |
| Out | 78 | 0 | 1 | 1 | 5 | 6 |
| Slant | 82 | 0 | 0 | 2 | 9 | 11 |

When no cut is found, the whole route counts as the opening, so the score is meaningless. `flags.csv` lists the receivers. This check reports problems and removes nobody.

## 2. Same receiver, same route, another attempt

Most receivers ran each route once. In 27 cases a receiver ran it twice or more, so we scored the first and last attempt separately, leaving their other routes unchanged.

| Sample | Cases | Correlation (95% interval) | Median gap | Gaps over 1 point |
|---|---:|---:|---:|---:|
| Every repeat | 27 | .01 (−.19, .38) | 0.59 | 9 |
| Clean recordings only | 22 | .56 (.18, .85) | 0.34 | 4 |
| Clean Out only | 13 | .57 (.07, .90) | 0.59 | 3 |

A correlation of 1 would mean perfect repeatability. Five cases with a bad recording from section 1 destroy the agreement. Without them it is moderate, and the interval is wide. Only one clean Hitch and three clean Slant repeats exist, so those routes cannot be judged separately. Five clean cases are Go routes, which have no NFL rating. Both attempts share the receiver's other routes, which makes agreement look better than it would in a full rerun.

## 3. How firm are the ranks?

Each row repeats the ranking 2,000 times. "New training group" redraws the receivers who define an average score. "Everyone runs again" moves each score by a gap seen in the 22 clean repeats.

| What changes | Route | Middle receiver's 95% rank range | Top-quarter receivers who stay there |
|---|---|---:|---:|
| New training group | Hitch | 9 places | 94% |
| New training group | Out | 7.5 places | 94% |
| New training group | Slant | 14 places | 91% |
| Everyone runs again | Hitch | 66 places | 62% |
| Everyone runs again | Out | 69 places | 55% |
| Everyone runs again | Slant | 71 places | 59% |

The choice of training receivers barely matters. Having only one attempt matters a great deal. A lead holds up this often when everyone runs again:

| Lead | Hitch | Out | Slant |
|---|---:|---:|---:|
| 0.5 points | 76% | 69% | 80% |
| 1 point | 87% | 81% | 91% |
| 2 points | 99% | 93% | 100% |

The second simulation is rough. It pools a few repeats across routes after adjusting for each route's spread, and adds noise to scores that already contain some.

## 4. Do the parts agree?

RSCR averages three parts: path, acceleration and velocity. Alpha near 1 means they measure one thing. Above .7 is a common minimum.

| Route | Alpha | Path and acceleration | Path and velocity | Acceleration and velocity |
|---|---:|---:|---:|---:|
| Hitch | .32 | .03 | .12 | .27 |
| Out | .40 | .06 | −.07 | .52 |
| Slant | −.19 | −.08 | −.09 | .00 |

The path part is almost unrelated to the other two. That may be fine if they are meant to capture different things, but the average then has no single meaning. Report the parts beside the total.

The comparison route matters too. A receiver's Hitch score against Go says little about their Hitch score against Out (correlation .09, 73 receivers). For Out the figure is .32. Slant comparisons range from .45 to .68. Scores built from fewer comparisons are therefore not interchangeable with complete ones.

## 5. Draft classes

Share of score differences explained by draft year alone:

| Route | Path | Acceleration | Velocity | RSCR |
|---|---:|---:|---:|---:|
| Hitch | 35% | 27% | 3% | 10% |
| Out | 70% | 4% | 2% | 7% |
| Slant | 55% | 9% | 3% | 6% |

Receivers should not become better disguised as a whole from one year to the next, so the path part is probably picking up how each year was recorded. Time before the receiver reaches 1 yd/s averages 0.52 seconds on 2024 Outs, compared with 0.22 in 2023 and 0.18 in 2025. On 2023 Slants it averages 0.71 seconds, compared with 0.34 and 0.16. Scored against only the other two classes, 2023 Slants average −3.4 instead of −0.1. Compare receivers within a class until this is fixed.

## 6. Small timing errors

Move one timing point for one receiver's route at a time and compare with everyone else's original score.

| Change | Hitch | Out | Slant |
|---|---:|---:|---:|
| Cut marked 0.1 s earlier | 16 places | 8.5 places | 5 places |
| Cut marked 0.1 s later | 16 places | 11 places | 4.5 places |
| Recording starts 0.1 s later | 8.5 places | 5 places | 2 places |
| Recording starts 0.3 s later | 28.5 places | 23 places | 9.5 places |

These are median moves among about 80 receivers. Hitch is the most sensitive. The start rows should shrink once the slow-start fix merges, which makes them a good check of that fix.

## 7. What high scorers look like

Out scores fall as the opening gets longer (rank correlation −.67 with its duration, −.48 with its length in yards). The top quarter cut after 1.5 seconds and the bottom quarter after 1.9. Slant openings cover only about 1 yard in both groups. Hitch differences are small. These patterns suggest Out scores partly measure route length, not disguise.

## What was left out

BER's calibration check compares the score with NFL separation. RSCR is not fitted to NFL results, so it has nothing to calibrate. Whether RSCR relates to separation belongs to the main analysis. No NFL outcomes were used here.
