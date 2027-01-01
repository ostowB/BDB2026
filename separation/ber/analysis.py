"""Assemble matched BER and separation observations without fitting a joint model."""
from pathlib import Path

import numpy as np
import pandas as pd

from separation.ber.coverage.inputs import BASE, COVER, GROUP, LOCAL, Y, development
from separation.ber.score import KEY, TERMS, eligible, screened_inputs
from separation_outputs import ACTUAL, EXPECTED, KEYS, load_separation

CONTEXT = ["cushion", "receiver_alignment", "in_motion_at_ball_snap", "down",
           "yards_to_go", "offense_formation", "yards_to_goal"]
CONTROLS = ["combine_height", "combine_weight", "forty", "three_cone", "short_shuttle"]
MATCH = KEYS + ["route_ran", COVER]


def training_pairs(plays, held, ratings):
    """Average only matched, eligible repeats, preserving one row per WR-play."""
    if not eligible(ratings).all() or ratings.duplicated(GROUP[:-1]).any():
        raise ValueError("Regenerate screened BER predictions")
    if held.duplicated(KEYS + ["seed"]).any():
        raise ValueError("Duplicate receiver-play in a repeat")
    means = held.groupby(GROUP)[Y].mean()
    check = ratings.merge(means.reset_index(), on=GROUP, how="outer", validate="one_to_one")
    if not np.allclose(check.actual, check[Y], atol=1e-8, rtol=0):
        raise ValueError("Regenerate coverage inputs to match the current BER folds")
    joined = held.merge(ratings[GROUP + ["BER", "ber_predicted_yards"]], on=GROUP,
                        validate="many_to_one", suffixes=("", "_ref"))
    if not np.allclose(joined.BER, joined.BER_ref):
        raise ValueError("Stale play-level BER values")
    counts = ratings.groupby(KEY).size()
    scores = joined.groupby(MATCH, as_index=False).agg(
        BER=("BER", "mean"), ber_predicted_yards=("ber_predicted_yards", "mean"),
        adjusted_separation=(Y, "mean"), ber_repeats=("seed", "size"))
    frame = plays.drop(columns=[EXPECTED, Y]).merge(scores, on=MATCH, how="left",
                                                  validate="one_to_one")
    expected = frame.set_index(KEY).index.map(counts).fillna(0)
    if len(scores) != frame.BER.count() or not np.array_equal(frame.ber_repeats.fillna(0), expected):
        raise ValueError("Held-out plays do not match the training population")
    frame = frame.dropna(subset=["BER"]).copy()
    frame[EXPECTED] = frame[ACTUAL] - frame[Y]
    frame["ber_source"] = "out_of_fold"
    return frame


def attach_rscr(frame, rscr=None):
    """Match route-specific ratings or a single rating per receiver."""
    result = frame.drop(columns=["RSCR", "BER_x_RSCR"], errors="ignore")
    if rscr is None:
        result["RSCR"] = np.nan
    else:
        keys = ["nfl_id"]
        if "route_ran" in rscr.columns:
            keys.append("route_ran")
        scores = rscr[keys + ["RSCR"]].copy()
        scores["RSCR"] = pd.to_numeric(scores.RSCR, errors="raise")
        if scores[keys].isna().any().any() or np.isinf(scores.RSCR).any():
            raise ValueError("Invalid RSCR input")
        result = result.merge(scores, how="left", on=keys, validate="many_to_one")
    result["BER_x_RSCR"] = result.BER * result.RSCR
    return result


def build_play_table(source, attempts, ratings, splits, rscr=None):
    """Load existing separation outputs and screened, held-out BER scores."""
    cache = LOCAL / "development.csv"
    oof = pd.read_csv(BASE / "training_oof.csv")
    held = pd.read_csv(cache) if cache.exists() else development()
    frames = []
    for label, ids in splits.items():
        plays = load_separation(label)
        if set(plays.nfl_id) != set(ids):
            raise ValueError(f"Wrong receiver split for {label}")
        plays = plays[MATCH + ["split", ACTUAL, EXPECTED, Y] + CONTEXT]
        if label == "train":
            frame = training_pairs(plays, held, oof)
        else:
            columns = KEY + ["BER_screened", "ber_predicted_yards"]
            frame = plays.merge(ratings[columns], on=KEY, how="left", validate="many_to_one")
            frame = frame.dropna(subset=["BER_screened"]).rename(columns={"BER_screened": "BER"})
            frame["ber_source"] = "frozen_training_model"
            frame["ber_repeats"] = 0
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if data.duplicated(KEYS).any() or data.groupby("nfl_id").split.nunique().gt(1).any():
        raise ValueError("Duplicate play or receiver overlap")
    if data.groupby(["game_id", "play_id"]).split.nunique().gt(1).any():
        raise ValueError("Shared play across splits")
    meta = source[MATCH + [ACTUAL, "display_name", "season"]]
    data = data.merge(meta, on=MATCH, how="left", validate="one_to_one", suffixes=("", "_source"))
    np.testing.assert_allclose(data[ACTUAL], data.pop(ACTUAL+"_source"), equal_nan=False)
    np.testing.assert_allclose(data[ACTUAL]-data[EXPECTED], data[Y], atol=1e-8, equal_nan=False)
    data["ber_repeats"] = data.ber_repeats.astype(int)
    data["coverage_family"] = data[COVER].str.rsplit("_", n=1).str[-1]
    if not data.coverage_family.isin(["MAN", "ZONE", "PREVENT"]).all():
        raise ValueError("Unknown coverage")
    inputs = screened_inputs(attempts)
    valid = attempts.loc[attempts.peak_break_speed.ge(1)].groupby(KEY)
    inputs["break_duration"] = valid.break_duration.mean()
    inputs["angular_velo"] = valid.angular_velo.mean()
    inputs["usable_attempts"] = valid.size()
    inputs["draft_year"] = valid.draft_year.first()
    data = data.join(inputs, on=KEY, validate="many_to_one")
    if data.usable_attempts.isna().any():
        raise ValueError("No screened Combine attempt")
    join = ["nfl_id", "draft_year"]
    drills = pd.read_csv(Path("nfl-big-data-bowl-2027")/"combine_results.csv",
                         usecols=join+CONTROLS)
    data = data.merge(drills, on=join, how="left", validate="many_to_one")
    data["route_count"] = data.groupby(KEY).play_id.transform("size")
    data["coverage_count"] = data.groupby(KEY + [COVER]).play_id.transform("size")
    data = attach_rscr(data, rscr)
    columns = ["split", "nfl_id", "display_name", "draft_year", "season", "game_id",
               "play_id", "route_ran", COVER, "coverage_family", "BER", "RSCR", "BER_x_RSCR",
               ACTUAL, EXPECTED, Y, "ber_predicted_yards", "ber_source", "ber_repeats",
               "route_count", "coverage_count", "usable_attempts", "break_duration",
               "angular_velo", *TERMS, *CONTEXT, *CONTROLS]
    return data[columns]


def summarize_routes(plays):
    """One row per eligible WR-route using existing scores and play means."""
    if plays.duplicated(KEYS).any() or plays.groupby("nfl_id").split.nunique().gt(1).any():
        raise ValueError("Duplicate play or receiver overlap")
    keep = ["split", "display_name", "draft_year", "BER", "RSCR", "BER_x_RSCR",
            "ber_predicted_yards", "ber_source", "ber_repeats", "usable_attempts",
            "break_duration", "angular_velo", *TERMS, *CONTROLS]
    grouped = plays.groupby(KEY, sort=False)
    if grouped[keep].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Receiver-route attributes vary across plays")
    means = grouped.agg(
        n_plays=("play_id", "size"),
        n_games=("game_id", "nunique"),
        avg_actual_separation=(ACTUAL, "mean"),
        avg_expected_separation=(EXPECTED, "mean"),
        avg_adjusted_separation=(Y, "mean"),
    )
    frame = grouped[keep].first().join(means).reset_index()
    if frame.n_plays.sum() != len(plays):
        raise ValueError("Incomplete receiver-route summary")
    first = ["split", "nfl_id", "display_name", "draft_year", "route_ran",
             "BER", "RSCR", "BER_x_RSCR", *means.columns]
    return frame[first + [c for c in keep if c not in first]].sort_values(
        ["display_name", "nfl_id", "route_ran"], ignore_index=True)


def build_final(source, attempts, ratings, splits, rscr=None):
    return summarize_routes(build_play_table(source, attempts, ratings, splits, rscr))
