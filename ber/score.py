"""Apply the frozen signed models without reading NFL outcomes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAX_ABS_Z = 4.0
KEY = ["nfl_id", "route_ran"]
MODELS = json.loads(Path(__file__).with_name("models.json").read_text())
TERMS = list(dict.fromkeys(c for model in MODELS.values() for c in model["terms"]))


def predict(frame, model):
    x = frame[model["terms"]].to_numpy(dtype=float)
    z = (x - model["mean"]) / model["sd"]
    yards = model["intercept"] + z @ model["beta"]
    ref = np.asarray(model["reference"])
    return pd.DataFrame({
        "BER": 100 + 15 * (yards - ref.mean()) / ref.std(),
        "ber_predicted_yards": yards,
        "ber_max_abs_z": np.abs(z).max(axis=1),
    }, index=frame.index)


def screened_inputs(attempts):
    """Average usable attempts before applying a model-specific range check."""
    clean = attempts.loc[attempts.peak_break_speed.ge(1)].rename(
        columns={"speed_retention_%": "speed_retention"})
    return clean.groupby(KEY)[TERMS].mean()


def eligible(predictions):
    return predictions.BER.notna() & predictions.ber_max_abs_z.le(MAX_ABS_Z)


def aggregate(attempts):
    cols = ["break_duration", "angular_velo", *TERMS]
    attempts = attempts.rename(columns={"speed_retention_%": "speed_retention"})
    grouped = attempts.groupby(KEY)
    if grouped.draft_year.nunique().gt(1).any():
        raise ValueError("Multiple Combine years for one receiver and route")
    result = grouped[cols].mean()
    result["route_attempts"] = grouped.size()
    result["valid_attempts"] = grouped.break_duration.count()
    # The provisional screen is separate from the original full-sample score.
    clean = attempts[attempts.peak_break_speed.ge(1)].groupby(KEY)
    screened = screened_inputs(attempts).reindex(result.index)
    result["ber_excluded"] = result.valid_attempts - clean.size().reindex(result.index, fill_value=0)
    raw, review = [], []
    for route, group in result.groupby(level="route_ran"):
        raw.append(predict(group, MODELS[route]))
        review.append(predict(screened.loc[group.index], MODELS[route]))
    result = result.join(pd.concat(raw).rename(
        columns={"ber_predicted_yards": "ber_predicted_yards_raw"}))
    check = pd.concat(review).reindex(result.index)
    keep = eligible(check)
    result["BER_screened"] = check.BER.where(keep)
    result["ber_predicted_yards"] = check.ber_predicted_yards.where(keep)
    result["ber_max_abs_z_screened"] = check.ber_max_abs_z
    result["ber_status"] = np.select(
        [check.BER.isna(), check.ber_max_abs_z.gt(MAX_ABS_Z), result.ber_excluded.gt(0)],
        ["No usable attempt", "Outside input range", "Rescored"], default="OK")
    return result.reset_index()
