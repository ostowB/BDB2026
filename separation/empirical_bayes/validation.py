"""Earlier games predict later unshrunk play residuals, averaged by WR-route."""
import numpy as np
import pandas as pd

from separation import model as es
from separation.empirical_bayes.model import KEY, Y, estimate, fit

METHODS = ["raw_mean", "route_mean", "zero", "eb_estimate"]


def halves(rows):
    """Keep whole games together. A single game provides no later comparison."""
    dates = rows[KEY + ["game_id"]].drop_duplicates().sort_values(KEY + ["game_id"])
    grouped = dates.groupby(KEY)
    dates["early"] = grouped.cumcount() < grouped.game_id.transform("size") // 2
    tagged = rows.merge(dates, on=KEY + ["game_id"], validate="many_to_one")
    return tagged[tagged.early], tagged[~tagged.early]


def compare(early, later, parameters):
    if set(map(tuple, early[KEY + ["game_id"]].values)) & set(map(tuple, later[KEY + ["game_id"]].values)):
        raise ValueError("Overlapping history and evaluation games")
    estimates = estimate(early, parameters)
    future = later.groupby(KEY)[Y].agg(later_mean="mean", later_plays="size").reset_index()
    result = estimates.merge(future, on=KEY, validate="one_to_one")
    result["zero"] = 0.
    return result


def refit(early, evaluation):
    """Past-only CatBoost refit. Grouped predictions for training history."""
    past = early.copy()
    held = evaluation.copy()
    for fold, receivers in past.groupby("fold"):
        source = es.exclude_shared(past[past.fold != fold], receivers)
        model = es.cat_model().set_params(thread_count=3)
        model.fit(source[es.FEATURES], source[es.TARGET])
        past.loc[receivers.index, Y] = receivers[es.TARGET] - model.predict(receivers[es.FEATURES])
    source = es.exclude_shared(past, held)
    model = es.cat_model().set_params(thread_count=3)
    model.fit(source[es.FEATURES], source[es.TARGET])
    held[Y] = held[es.TARGET] - model.predict(held[es.FEATURES])
    return past, held


def rolling(train, valid):
    """Use only training data available at the end of week 9 each season."""
    games = pd.read_csv("nfl-big-data-bowl-2027/games.csv", usecols=["game_id", "season", "week"])
    train = train.merge(games, on="game_id", validate="many_to_one")
    valid = valid.merge(games, on="game_id", validate="many_to_one")
    for frame in [train, valid]:
        if frame[["season", "week"]].isna().any().any():
            raise ValueError("Unknown game")
        for c in es.CATEGORIES:
            frame[c] = frame[c].astype(str)
    runs = []
    for season in sorted(train.season.unique()):
        before = (train.season < season) | ((train.season == season) & (train.week <= 9))
        history, scored = refit(train[before], valid[valid.season <= season])
        prior = fit(history)
        later = (scored.season == season) & (scored.week > 9)
        result = compare(scored[~later], scored[later], prior)
        runs.append(result.assign(season=season))
    return pd.concat(runs, ignore_index=True)


def report(predictions):
    """Equal WR weight. Resample paired errors for whole receivers."""
    results = []
    for route, sample in [("ALL", predictions), *predictions.groupby("route_ran")]:
        errors = sample[METHODS].sub(sample.later_mean, axis=0)
        absolute = errors.abs().groupby(sample.nfl_id).mean()
        square = errors.pow(2).groupby(sample.nfl_id).mean()
        for method in METHODS:
            row = dict(route_ran=route, method=method, receivers=len(absolute),
                       observations=len(sample), mae=absolute[method].mean(),
                       rmse=np.sqrt(square[method].mean()))
            for reference in ["raw_mean", "route_mean", "zero"]:
                change = (absolute[method] - absolute[reference]).values
                draws = np.random.default_rng(42).choice(change, (10000, len(change))).mean(axis=1)
                row[f"vs_{reference}"] = change.mean()
                row[f"low_{reference}"], row[f"high_{reference}"] = np.quantile(draws, [.025, .975])
            results.append(row)
    return pd.DataFrame(results)
