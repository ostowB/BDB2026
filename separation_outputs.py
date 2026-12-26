"""Read saved receiver-play predictions without training CatBoost."""
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent / "outputs" / "separation"
FILES = {"train": "train_oof.csv", "validation": "validation.csv", "test": "test.csv"}
KEYS = ["game_id", "play_id", "nfl_id"]
ACTUAL = "separation_at_pass_forward"
EXPECTED = "expected_separation"
ADJUSTED = "adjusted_separation"


def load_separation(split="train", *, plays=None):
    """Return one split, optionally adding columns from data_prep.df_plays."""
    if split not in FILES:
        raise ValueError("Choose train, validation or test")
    frame = pd.read_csv(OUTPUT / FILES[split]).drop(columns=["mean", "linear"], errors="ignore")
    if frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError("Invalid receiver-play keys")
    if not np.isfinite(frame[[ACTUAL, EXPECTED, ADJUSTED]]).all().all() or not np.allclose(
        frame[ACTUAL] - frame[EXPECTED], frame[ADJUSTED], atol=1e-8, rtol=0
    ):
        raise ValueError("Invalid separation values")
    frame["split"] = split
    if plays is None:
        return frame
    # Preserve only scored rows. Verify their source outcomes and route labels.
    match = KEYS + ["route_ran", "team_coverage_type"]
    extra = plays.columns.difference(frame.columns).tolist()
    joined = frame.merge(plays[match + extra + [ACTUAL]], on=match, how="left",
                         validate="one_to_one", suffixes=("", "_source"))
    if not np.allclose(joined[ACTUAL], joined.pop(ACTUAL + "_source")):
        raise ValueError("Saved predictions do not match the source plays")
    return joined
