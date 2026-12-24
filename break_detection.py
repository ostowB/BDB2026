import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
# GO supplies a stem for RSCR only. Both speed-out labels map to NFL OUT.
BER_ROUTES = {
    "SLANT_ROUTE_LEFT": "SLANT",
    "SPEED_OUT_LEFT": "OUT",
    "SPEED_OUT_ROUTE_LEFT": "OUT",
    "CURL_ROUTE_RIGHT": "HITCH",
}
RSCR_ROUTES = {**BER_ROUTES, "GO_ROUTE_RIGHT": "GO"}

df = pd.read_csv("nfl-big-data-bowl-2027/combine_tracking.csv")
frames = df.loc[
    df["drill_type"].eq("SKILL_DRILLS_WR")
    & df["entity_type"].eq("PLAYER")
    & df["drill_name"].isin(RSCR_ROUTES)
].sort_values("time")
attempt_keys = ["event_id", "nfl_id", "draft_year", "drill_type", "drill_name", "attempt", "entity_type"]
df_stems = frames.groupby(attempt_keys, as_index=False).agg(
    {field: list for field in ["time", "x", "y", "s", "a", "dis", "dir"]}
)
df_stems["route_ran"] = df_stems["drill_name"].map(RSCR_ROUTES)
df_wr = df_stems.loc[df_stems["drill_name"].isin(BER_ROUTES)].copy().reset_index(drop=True)

FRAME_SECONDS = 0.1
MIN_START_SPEED_YPS = 2.0
# Provisional inclusive ranges for the midpoint of a turn, in downfield yards.
BREAK_DEPTH_YARDS = {
    "SLANT": (2, 7),
    "OUT": (5, 15),
    "HITCH": (9, 14),
}
# Signed heading change for the current Combine drills. Both Out labels turn left.
EXPECTED_DIRECTION = {"SLANT": 1, "OUT": -1, "HITCH": -1}

def curl_down_frame(angles, x, first, last):
    """Find the first negative turn through 270° (toward the start of the route)."""
    for i in range(first, last):
        if x[i + 1] - x[0] < BREAK_DEPTH_YARDS["HITCH"][0]:
            continue
        # A turn from 5° to 260° crosses 360° before reaching 270°.
        change = (angles[i + 1] - angles[i] + 180) % 360 - 180
        distance_to_down = (angles[i] - 270) % 360
        if change < 0 and distance_to_down <= -change:
            return i if distance_to_down <= -change / 2 else i + 1
    return None


def calculate_break_point(angle_list, speeds, x, route_ran, min_start_speed=MIN_START_SPEED_YPS):
    """Return [stem, break, exit] as three lists of zero-based frame indices.
    Each interval belongs to its ending frame. Frame zero starts the stem.
    If no break is detected, all frames stay in the stem.
    """
    if not len(x) == len(speeds) == len(angle_list):
        raise ValueError("Expected one speed and x coordinate per direction frame.")
    min_depth, max_depth = BREAK_DEPTH_YARDS[route_ran]
    expected_direction = EXPECTED_DIRECTION[route_ran]

    # Wait for the receiver to get moving. Keep later braking in the search.
    first_running_frame = 0
    while first_running_frame < len(speeds) and speeds[first_running_frame] < min_start_speed:
        first_running_frame += 1

    # Skip trailing slow frames without filtering out braking within the route.
    last_running_frame = len(speeds) - 1
    while last_running_frame >= first_running_frame and speeds[last_running_frame] < min_start_speed:
        last_running_frame -= 1

    # Velocity at index i describes the turn from frame i to frame i + 1.
    angular_velocities = []
    for i in range(len(angle_list) - 1):
        change = (angle_list[i + 1] - angle_list[i] + 180) % 360 - 180
        angular_velocities.append(change / FRAME_SECONDS)
    # If no candidate improves on straight movement, return no break.
    lowest_cost = sum(velocity ** 2 for velocity in angular_velocities)
    best_frames = []
    # Leave one or more intervals for both the stem and the exit.
    # Interval i ends at frame i + 1, so last_running_frame is the exclusive limit.
    stop = min(last_running_frame, len(angular_velocities) - 1)
    curl_end = None
    if route_ran == "HITCH":
        curl_end = curl_down_frame(angle_list, x, first_running_frame, stop)
    for start in range(max(1, first_running_frame), stop):
        for end in range(start, stop):
            # For looping curls, the rest of the circle belongs to the exit.
            if curl_end is not None and end + 1 != curl_end:
                continue
            # The turn spans frames start through end + 1. Check its center
            # so a valid cut can begin or finish outside the depth window.
            midpoint = (start + end + 1) // 2
            depth = x[midpoint] - x[0]
            if not min_depth <= depth <= max_depth:
                continue
            turn = angular_velocities[start:end + 1]
            # Require the correct net turn, allowing brief corrections within it.
            total_turn = sum(turn)
            if total_turn * expected_direction <= 0:
                continue
            stem = angular_velocities[:start]
            exit_segment = angular_velocities[end + 1:]
            # Stem and exit should stay near zero. The turn has its own mean.
            mean_turn = total_turn / len(turn)
            stem_cost = sum(velocity ** 2 for velocity in stem)
            break_cost = sum((velocity - mean_turn) ** 2 for velocity in turn)
            exit_cost = sum(velocity ** 2 for velocity in exit_segment)
            # Sum and compare costs.
            total_cost = stem_cost + break_cost + exit_cost
            if total_cost < lowest_cost:
                lowest_cost = total_cost
                best_frames = list(range(start + 1, end + 2))

    if not best_frames:
        return [list(range(len(angle_list))), [], []]
    stem_points = list(range(best_frames[0]))
    exit_points = list(range(best_frames[-1] + 1, len(angle_list)))
    return [stem_points, best_frames, exit_points]