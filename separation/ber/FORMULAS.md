# BER formula snapshot · December 29, 2026

These are the frozen signed hierarchical regressions for separation-based BER. The target is adjusted separation at throw. Only Combine measurements enter a player's score. Each route stands alone. Missing routes stay blank.

For each input, average the valid attempt measurements equally and compute z = (average − training mean) / training SD. The fixed prediction in yards is the intercept plus the sum of each z times its coefficient. BER = 100 + 15 × (prediction − reference mean) / reference SD. Both SDs use population denominators. Equivalently, start at 100 and add the points per SD times each z. The table rounds values for readability. The adjacent JSON preserves full precision and reference predictions.

## HITCH · 54 training receivers

Intercept 0.025720492 yd. Reference mean 0.025720492 yd and SD 0.139718588 yd.

| Input | Mean | SD | Yards per SD | Points per SD |
|---|---:|---:|---:|---:|
| turn | 103.4090963 | 20.7863497 | -0.06384481 | -6.854 |
| entry | 6.9325663 | 0.2797558 | +0.01020374 | +1.095 |
| bend2 | 99.1846841 | 13.2234193 | +0.19723373 | +21.175 |
| drop | 73.5723773 | 5.4937067 | -0.16267424 | -17.464 |
| gain | 14.5435846 | 5.4033911 | -0.18577045 | -19.944 |

## OUT · 55 training receivers

Intercept -0.011329878 yd. Reference mean -0.011329878 yd and SD 0.158211242 yd.

| Input | Mean | SD | Yards per SD | Points per SD |
|---|---:|---:|---:|---:|
| angular_speed | 50.1341736 | 5.0758132 | -0.10699453 | -10.144 |
| shorter_duration | -1.5627273 | 0.2093753 | +0.15867250 | +15.044 |
| speed_retention | -3.0479962 | 8.5109984 | -0.08283459 | -7.854 |

## SLANT · 53 training receivers

Intercept 0.032299630 yd. Reference mean 0.032299630 yd and SD 0.130064270 yd.

| Input | Mean | SD | Yards per SD | Points per SD |
|---|---:|---:|---:|---:|
| acceleration | 2.6286587 | 0.4523199 | -0.09615253 | -11.089 |
| bend2 | 18.9248431 | 3.1863120 | -0.09375152 | -10.812 |

## Measurement definitions

Use the existing detector at 10 Hz. Start at the frame immediately before the first turn interval and finish at the end of the last. Exit is the next frame. Speeds are in yards per second. Entry is the peak speed through start, minimum is taken from start through finish, and T is elapsed break time in seconds.

- turn is the absolute sum of signed heading changes wrapped to ±180°, in degrees.
- bend2 is the maximum angle between consecutive two-yard path chords centered at a break frame. The endpoints can fall beyond the detected break.
- drop = 100 × (entry − minimum) / entry. gain = 100 × (exit speed − minimum) / entry.
- angular_speed = turn / T. shorter_duration = −T. speed_retention = 100 × (exit speed / entry − 1).
- acceleration = (exit speed − start speed) / (T + 0.1).

## Interpretation

Hitch rewards less drop and less regain conditional on the other inputs. A negative gain can mean the player was still slowing at exit. Out rewards shorter duration at fixed angular speed, which also changes turn angle. At fixed angle, shortening increases angular speed and the two contributions compete. Slant rewards lower acceleration and smaller local bend. These conditional associations do not establish ideal technique.

Existing receiver-grouped development correlations were 0.3125 for Hitch, 0.2155 for Out and 0.1970 for Slant. All three 95% intervals for mean absolute error differences versus the training mean include zero. The same development folds informed feature choices. See [development metrics](../../outputs/ber/metrics.csv).
