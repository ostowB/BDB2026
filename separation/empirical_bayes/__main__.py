"""Run from the project root with python -m separation.empirical_bayes."""
from pathlib import Path

import numpy as np
import pandas as pd

from separation.empirical_bayes.model import KEY, estimate, fit
from separation.empirical_bayes.validation import compare, halves, report, rolling
from separation_outputs import KEYS, load_separation

DEST = Path(__file__).parent / "results"


def load():
    from data_prep import COVERAGE_TYPES, df_plays, train_ids, val_ids, test_ids
    from separation.model import exclude_shared

    parts = {}
    for split, ids in [("train", train_ids), ("validation", val_ids), ("test", test_ids)]:
        frame = load_separation(split)
        if set(frame.nfl_id) != set(ids):
            raise ValueError(f"Unexpected {split} receivers")
        source = df_plays[df_plays.nfl_id.isin(ids)]
        if split != "test":
            other = [*val_ids, *test_ids] if split == "train" else test_ids
            source = exclude_shared(source, df_plays[df_plays.nfl_id.isin(other)])
        if len(source) != len(frame):
            raise ValueError("Unexpected play count")
        keys = KEYS + ["route_ran", "team_coverage_type"]
        actual = "separation_at_pass_forward"
        matched = frame.merge(source[keys + [actual]], on=keys, how="left",
                              validate="one_to_one", suffixes=("", "_raw"))
        if not np.allclose(matched[actual], matched[actual + "_raw"], rtol=0, atol=1e-8):
            raise ValueError("Refresh separation predictions")
        for prior in parts.values():
            if len(exclude_shared(frame, prior)) != len(frame):
                raise ValueError("Play leakage")
        parts[split] = frame
    if set(parts["train"].team_coverage_type) != set(COVERAGE_TYPES):
        raise ValueError("Coverage mismatch")
    if parts["train"].groupby("nfl_id").fold.nunique().ne(1).any():
        raise ValueError("Invalid training folds")
    return parts


def main():
    DEST.mkdir(exist_ok=True)
    parts = load()
    train, valid = parts["train"], parts["validation"]
    params = fit(train)
    print(params.to_string(index=False), flush=True)
    params.to_csv(DEST / "parameters.csv", index=False)
    names = pd.read_csv("nfl-big-data-bowl-2027/players.csv", usecols=["nfl_id", "display_name"])
    tables = []
    for split, frame in parts.items():
        table = estimate(frame, params).merge(names, on="nfl_id", validate="many_to_one")
        if table.duplicated(KEY).any() or table.n_plays.sum() != len(frame):
            raise ValueError("Invalid aggregation")
        tables.append(table.assign(split=split))
    scores = pd.concat(tables, ignore_index=True)
    scores[["split", "nfl_id", "display_name", "route_ran", "n_games", "n_plays", "raw_mean",
            "route_mean", "game_weighted_mean", "reliability", "eb_estimate", "conditional_sd"]
           ].to_csv(DEST / "receiver_routes.csv", index=False)
    early, later = halves(valid)
    predictions = compare(early, later, params)
    predictions.to_csv(DEST / "halves_predictions.csv", index=False)
    scores = report(predictions)
    scores.to_csv(DEST / "halves_metrics.csv", index=False)
    print(scores.iloc[:, :6].round(4).to_string(index=False), flush=True)
    forecasts = rolling(train, valid)
    forecasts.to_csv(DEST / "rolling_predictions.csv", index=False)
    metrics = report(forecasts)
    metrics.to_csv(DEST / "rolling_metrics.csv", index=False)
    print(metrics.iloc[:, :6].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
