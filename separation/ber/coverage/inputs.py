"""Rebuild held-play outcomes using the same outer folds as BER validation."""
from pathlib import Path

import numpy as np
import pandas as pd

from separation.model import CATEGORIES, PLAY
from separation.ber.score import KEY, eligible
from separation.ber.validate import folds, score
from separation_outputs import load_separation

BASE = Path("outputs/ber")
LOCAL = BASE / "coverage"
GROUP = KEY + ["seed", "fold"]
COVER = "team_coverage_type"
Y = "adjusted_separation"


def development():
    training = load_separation("train")
    ratings = pd.read_csv(BASE / "training_oof.csv")
    if ratings.duplicated(GROUP[:-1]).any() or not eligible(ratings).all():
        raise ValueError("Regenerate screened training_oof.csv with separation.ber.validate")
    for col in CATEGORIES:
        training[col] = training[col].astype(str)
    parts = []
    for seed in sorted(ratings.seed.unique()):
        for fold, (train, held) in enumerate(folds(training, int(seed))):
            held[Y] = score(train, held)
            parts.append(held[PLAY + KEY + [COVER, Y]].assign(seed=seed, fold=fold))
    plays = pd.concat(parts, ignore_index=True)
    means = plays.groupby(GROUP)[Y].mean()
    np.testing.assert_allclose(ratings.actual, means.reindex(
        pd.MultiIndex.from_frame(ratings[GROUP])), atol=1e-8, rtol=0)
    return plays.merge(ratings[GROUP + ["BER"]], on=GROUP, validate="many_to_one")


def validation():
    held = load_separation("validation")
    ratings = pd.read_csv(BASE / "BER_details.csv", usecols=KEY + ["BER_screened"])
    data = held[PLAY + KEY + [COVER, Y]].merge(
        ratings, on=KEY, how="left", validate="many_to_one")
    return data.dropna(subset=["BER_screened"]).rename(
        columns={"BER_screened": "BER"}).assign(seed=0, fold=0)


def build():
    dev, val = development(), validation()
    if set(dev.nfl_id) & set(val.nfl_id) or not dev[PLAY].merge(val[PLAY]).empty:
        raise ValueError("Development overlaps validation")
    LOCAL.mkdir(exist_ok=True)
    for label, frame in [("development", dev), ("validation", val)]:
        if frame.duplicated(PLAY + ["seed", "nfl_id"]).any():
            raise ValueError("Duplicate receiver play in a repeat")
        frame.to_csv(LOCAL / f"{label}.csv", index=False)


if __name__ == "__main__":
    build()
