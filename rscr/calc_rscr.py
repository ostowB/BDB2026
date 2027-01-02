"""Route-specific RSCR from original stem distance, acceleration and velocity."""
from itertools import combinations
from pathlib import Path
import sys

# Direct script runs need the repository root for imports and relative CSV paths.
if __name__ == "__main__" and not __package__:
    import os

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    os.chdir(project_root)

import numpy as np
import pandas as pd
from data_prep import RSCR_ROUTES, build_df_final, df_summary, df_stems, player_ids, train_ids
from segmentation.route_segmentation import FRAME_SECONDS, segment_route

START_SPEED_YPS = 1.0
ROUTES = sorted(set(RSCR_ROUTES.values()))
# "original" is the positional distance column used by the existing reports.
CHANNELS = ["original", "acceleration", "velocity"]
KEYS = ["nfl_id", "route_ran"]


# Every drill runs toward +x. Left drills start near y = 40-45 yards and right
# drills near y = 8-18, so the outside is +y on the left and -y on the right.
def outside_sign(drill_name):
    """Return the multiplier that makes positive sideways motion mean outside."""
    if "_LEFT" in drill_name:
        return 1
    if "_RIGHT" in drill_name:
        return -1
    raise ValueError(f"No side in drill name: {drill_name}")


# 1. Keep positions from frame zero and motion from movement onset.
# Extracts the position, acceleration and velocity measurements from one route attempt's stem.
def stem_profile(row):
    """Preserve the original full stem even if the movement window is too short."""
    segments = segment_route(row.dir, row.s, row.x, row.route_ran)
    stem_indices = segments[0]

    # Measure position in yards relative to the first tracking frame.
    all_positions = np.column_stack((row.x, row.y))
    stem_positions = all_positions[stem_indices]
    starting_position = stem_positions[0]
    relative_positions = stem_positions - starting_position
    side = outside_sign(row.drill_name)
    relative_positions[:, 1] *= side

    start = None
    for frame_index in stem_indices:
        if row.s[frame_index] >= START_SPEED_YPS:
            start = frame_index
            break

    if start is None:
        return relative_positions, None

    # Include the final stem frame. Python slices exclude the stop index.
    stop = stem_indices[-1] + 1
    window = slice(start, stop)
    times = np.array(row.time[window], dtype="datetime64[ms]")
    interval_ms = round(FRAME_SECONDS * 1000)
    expected_interval = np.timedelta64(interval_ms, "ms")

    speed = np.asarray(row.s[window])
    angle = np.deg2rad(row.dir[window])
    vx = speed * np.sin(angle)
    vy = side * speed * np.cos(angle)
    acceleration = row.a[window]
    motion = np.column_stack((acceleration, vx, vy))  # yd/s², yd/s, yd/s

    # Keep only consecutive valid frames from movement onset.
    for i, frame in enumerate(motion):
        if not np.isfinite(frame).all():
            motion = motion[:i]
            break

        if i > 0:
            elapsed = times[i] - times[i - 1]
            if elapsed != expected_interval:
                motion = motion[:i]
                break

    if len(motion) < 2:
        return relative_positions, None
    return relative_positions, motion

# 2. Build one average path per route and keep each motion attempt separate.
# Organizes a receiver's attempts by route and averages repeated positional trajectories.
def route_profiles(group):
    average_paths = {}
    motion_attempts = {}

    for route, attempts in group.groupby("route_ran"):
        paths = []
        path_lengths = []
        motion_attempts[route] = []

        for row in attempts.itertuples():
            path, motion = stem_profile(row)
            paths.append(path)
            path_lengths.append(len(path))

            if motion is not None:
                motion_attempts[route].append(motion)

        shared_length = min(path_lengths)
        trimmed_paths = []
        for path in paths:
            trimmed_paths.append(path[:shared_length])

        average_paths[route] = np.mean(trimmed_paths, axis=0)

    return average_paths, motion_attempts


# 3. Compare two routes over their full overlapping stems.
# Calculates how far apart two route trajectories are over their overlapping stems.
def position_distance(first_path, second_path):
    """Mean distance in yards between corresponding positions."""
    frames = min(len(first_path), len(second_path))
    difference = first_path[:frames] - second_path[:frames]
    x_gap = difference[:, 0]
    y_gap = difference[:, 1]
    distances = np.sqrt(x_gap ** 2 + y_gap ** 2)
    return np.mean(distances)


# Calculates how different two routes' acceleration and velocity profiles are across all repeated attempts.
def motion_distances(first_attempts, second_attempts):
    """Average acceleration and velocity RMSE across all repeat combinations."""
    errors = []
    for first in first_attempts:
        for second in second_attempts:
            frames = min(len(first), len(second))
            difference = first[:frames] - second[:frames]

            # Average squared differences across frames for each column.
            squared_errors = difference ** 2
            mean_errors = np.mean(squared_errors, axis=0)
            acceleration_mse = mean_errors[0]
            vx_mse = mean_errors[1]
            vy_mse = mean_errors[2]

            acceleration_rmse = np.sqrt(acceleration_mse)
            velocity_rmse = np.sqrt(vx_mse + vy_mse)
            errors.append((acceleration_rmse, velocity_rmse))

    # Keep the position distance for training even if motion is unavailable.
    if len(errors) == 0:
        return np.nan, np.nan

    average_errors = np.mean(errors, axis=0)
    return average_errors[0], average_errors[1]


# Generates every available route combination for a receiver and calculates the three distances for each pair.
def pair_distances(group):
    paths, motions = route_profiles(group)
    available_routes = sorted(paths.keys())

    for first, second in combinations(available_routes, 2):
        position = position_distance(paths[first], paths[second])
        acceleration, velocity = motion_distances(motions[first], motions[second])
        yield first, second, position, acceleration, velocity


# 4. Use training receivers for both rounds of standardization.
# Converts measurements into Z-scores using training receivers' means and standard deviations.
def standardize(data, groups, training_ids):
    # Keep every receiver in the table so each row gets its group's statistics.
    training = data.copy()
    is_training = data["nfl_id"].isin(training_ids)
    training.loc[~is_training, CHANNELS] = np.nan

    reference = training.groupby(groups)[CHANNELS]
    means = reference.transform("mean")
    standard_deviations = reference.transform("std")

    scores = pd.DataFrame(index=data.index)
    for channel in CHANNELS:
        deviation = standard_deviations[channel]
        if deviation.isna().any() or (deviation <= 0).any():
            raise ValueError(f"Insufficient training variation for {channel} in {groups}")

        centered = data[channel] - means[channel]
        scores[channel] = centered / deviation
    return scores

# Calculates and standardizes every receiver's route-pair distances, reversing the scores so higher means more consistent.
def score_pairs(attempts, receivers, training_ids):
    selected = attempts[attempts["nfl_id"].isin(receivers)]
    rows = []
    for receiver, group in selected.groupby("nfl_id"):
        for first, second, position, acceleration, velocity in pair_distances(group):
            rows.append({
                "nfl_id": receiver,
                "first": first,
                "second": second,
                "original": position,
                "acceleration": acceleration,
                "velocity": velocity,
            })

    pairs = pd.DataFrame(rows)
    pair_keys = ["first", "second"]
    scores = standardize(pairs, pair_keys, training_ids)

    # Reverse the sign because smaller distances mean greater consistency.
    for channel in CHANNELS:
        pairs[channel] = -scores[channel]
    return pairs.dropna(subset=CHANNELS)

# 5. Average the eligible pairs for each receiver and route.
# Averages eligible route comparisons to obtain three consistency scores per receiver per route.
def average_pairs(pairs):
    rows = []
    for pair in pairs.itertuples():
        # A pair can contribute to both ratings or only to Slant.
        for route in (pair.first, pair.second):
            includes_slant = pair.first == "SLANT" or pair.second == "SLANT"
            if route in ("OUT", "HITCH") and includes_slant:
                continue

            rows.append({
                "nfl_id": pair.nfl_id,
                "route_ran": route,
                "original": pair.original,
                "acceleration": pair.acceleration,
                "velocity": pair.velocity,
            })

    eligible_pairs = pd.DataFrame(rows)
    grouped = eligible_pairs.groupby(KEYS)
    averages = grouped[CHANNELS].mean()
    pair_counts = grouped.size()
    return averages.reset_index(), pair_counts


# 6. Standardize within each route and give each channel one third of the rating.
# Runs the entire calculation, re-standardizes the three attributes and averages them into the final RSCR.
def calculate_rscr(attempts, receivers, training_ids):
    pairs = score_pairs(attempts, receivers, training_ids)
    routes, pair_counts = average_pairs(pairs)
    scores = standardize(routes, ["route_ran"], training_ids)

    for channel in CHANNELS:
        routes[channel] = scores[channel]

    # Leave RSCR missing for receivers with zero eligible pairs on a route.
    all_routes = pd.MultiIndex.from_product([receivers, ROUTES], names=KEYS)
    result = routes.set_index(KEYS).reindex(all_routes)
    total = result["original"] + result["acceleration"] + result["velocity"]
    result["RSCR"] = total / 3
    result["rscr_pairs"] = pair_counts.reindex(all_routes, fill_value=0)
    return result


ratings = calculate_rscr(df_stems, player_ids, train_ids)


def __getattr__(name):
    # Standalone ratings work before the BER validation files exist.
    if name != "df_final":
        raise AttributeError(name)
    frame = build_df_final(ratings.reset_index())
    counts = ratings["rscr_pairs"]
    globals()["df_final"] = frame.join(counts, on=KEYS, validate="one_to_one")
    return globals()["df_final"]


# Use all matched routes for standings, including those screened out of BER.
columns = ["nfl_id", "route_ran", "display_name"]
standings = df_summary[columns].drop_duplicates(KEYS)
standings = standings.join(ratings[["RSCR", "rscr_pairs"]], on=KEYS, validate="one_to_one")
standings = standings.sort_values(
    by=["route_ran", "RSCR"],
    ascending=[True, False],
)
route_ranks = standings.groupby("route_ran").cumcount() + 1
standings.index = route_ranks
standings.index.name = "Rank"


def main():
    output = Path("outputs/rscr")
    output.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(output / "ratings.csv")
    standings.to_csv(output / "standings.csv")
    print(standings.to_string())


if __name__ == "__main__":
    main()
