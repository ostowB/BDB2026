"""Measure each Combine attempt before averaging repetitions."""
import numpy as np
import pandas as pd

from segmentation.route_segmentation import FRAME_SECONDS, segment_route


# GO supplies a stem for RSCR only. Both speed-out labels map to NFL OUT.
BER_ROUTES = {
    "SLANT_ROUTE_LEFT": "SLANT",
    "SPEED_OUT_LEFT": "OUT",
    "SPEED_OUT_ROUTE_LEFT": "OUT",
    "CURL_ROUTE_RIGHT": "HITCH",
}
RSCR_ROUTES = {**BER_ROUTES, "GO_ROUTE_RIGHT": "GO"}


def load_combine_attempts():
    """Return all stem attempts and the subset with directional breaks."""
    tracking = pd.read_csv("nfl-big-data-bowl-2027/combine_tracking.csv")
    frames = tracking.loc[
        tracking["drill_type"].eq("SKILL_DRILLS_WR")
        & tracking["entity_type"].eq("PLAYER")
        & tracking["drill_name"].isin(RSCR_ROUTES)
    ].sort_values("time")
    attempt_keys = ["event_id", "nfl_id", "draft_year", "drill_type", "drill_name", "attempt", "entity_type"]
    df_stems = frames.groupby(attempt_keys, as_index=False).agg(
        {field: list for field in ["time", "x", "y", "s", "a", "dis", "dir"]}
    )
    df_stems["route_ran"] = df_stems["drill_name"].map(RSCR_ROUTES)
    df_wr = df_stems.loc[df_stems["drill_name"].isin(BER_ROUTES)].copy().reset_index(drop=True)
    return df_stems, df_wr


def sharpness(x, y, start, end):
    """Largest bend between adjacent two-yard chords centered inside the break."""
    xy = np.column_stack([x, y])
    distance = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    centers = distance[start:end + 1]
    centers = centers[(centers >= 2) & (centers + 2 <= distance[-1])]
    if not len(centers):
        return np.nan
    points = centers[:, None] + [-2, 0, 2]
    positions = np.stack([np.interp(points, distance, c) for c in xy.T], axis=-1)
    chords = np.diff(positions, axis=1)
    lengths = np.linalg.norm(chords, axis=2, keepdims=True)
    if np.any(lengths == 0):
        return np.nan
    unit = chords / lengths
    cosine = (unit[:, 0] * unit[:, 1]).sum(axis=1).clip(-1, 1)
    return np.degrees(np.arccos(cosine)).max()


def measure(row):
    times = pd.to_datetime(row.time)
    if not np.allclose(np.diff(times) / np.timedelta64(1, "s"), FRAME_SECONDS):
        raise ValueError("Expected continuous 10 Hz Combine frames")
    _, points, _ = segment_route(row.dir, row.s, row.x, row.route_ran)
    if not points:
        return {}
    return measure_window(row, points[0] - 1, points[-1])


def measure_window(row, i, j):
    """Measure an inclusive break window with an available exit frame."""
    points = range(i + 1, j + 1)
    duration = len(points) * FRAME_SECONDS
    signed = sum((row.dir[k] - row.dir[k - 1] + 180) % 360 - 180 for k in points)
    entry, exit_speed = max(row.s[:i + 1]), row.s[j + 1]
    speeds = row.s[i:j + 1]
    minimum = min(speeds)
    if entry <= 0:
        return {}
    return {
        "break_duration": duration, "angular_velo": signed / duration,
        "angular_speed": abs(signed) / duration, "shorter_duration": -duration,
        "speed_retention_%": 100 * (exit_speed - entry) / entry,
        "turn": abs(signed), "entry": entry, "bend2": sharpness(row.x, row.y, i, j),
        "drop": 100 * (entry - minimum) / entry,
        "gain": 100 * (exit_speed - minimum) / entry,
        "acceleration": (exit_speed - row.s[i]) / (duration + FRAME_SECONDS),
        "peak_break_speed": max(speeds),
    }


def add_components(attempts):
    rows = [measure(row) for row in attempts.itertuples()]
    return attempts.join(pd.DataFrame(rows, index=attempts.index))
