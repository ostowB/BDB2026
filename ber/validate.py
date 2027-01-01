"""Development CV for separation BER. Refit the context model inside each split."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from separation.model import cat_model, exclude_shared, FEATURES, CATEGORIES, TARGET
from separation_outputs import load_separation
from .fit import fit
from .score import KEY, MODELS, eligible, predict, screened_inputs


def score(train, held):
    fit = exclude_shared(train, held)
    model = cat_model().set_params(thread_count=4)
    model.fit(fit[FEATURES], fit[TARGET])
    return held[TARGET] - model.predict(held[FEATURES])


def folds(data, seed):
    cv = GroupKFold(5, shuffle=True, random_state=seed)
    for tr, va in cv.split(data, groups=data.nfl_id):
        held = data.iloc[va]
        yield exclude_shared(data.iloc[tr], held), held.copy()


def receiver_weights(frame):
    """Give each WR total weight one across the retained repeats of a route."""
    return 1.0 / frame.groupby("nfl_id").nfl_id.transform("size")


def report(frame):
    reports = []
    for route, g in frame.groupby("route_ran"):
        w = receiver_weights(g).to_numpy()
        x = g.ber_predicted_yards.to_numpy()
        y = g.actual.to_numpy()
        dx = x - np.average(x, weights=w)
        dy = y - np.average(y, weights=w)
        denom = np.sqrt((w @ (dx**2)) * (w @ (dy**2)))
        reports.append(dict(
            route=route, receivers=g.nfl_id.nunique(),
            r=(w @ (dx * dy)) / denom if denom else np.nan,
            mae=np.average(abs(x - y), weights=w),
            rmse=np.sqrt(np.average((x - y)**2, weights=w))))
    return pd.DataFrame(reports)


def main():
    from data_prep import df_wr, train_ids

    inputs = screened_inputs(df_wr)

    data = load_separation("train")
    if set(data.nfl_id) != set(train_ids):
        raise ValueError("Unexpected training receivers")
    for col in CATEGORIES:
        data[col] = data[col].astype(str)
    rows = []
    for seed in [43, 97]:
        for i, (train, held) in enumerate(folds(data, seed)):
            held["adjusted_separation"] = score(train, held)
            train["adjusted_separation"] = np.nan
            for inner, val in folds(train, seed + 10 + i):
                train.loc[val.index, "adjusted_separation"] = score(inner, val)
            assert train.adjusted_separation.notna().all()
            for route, spec in MODELS.items():
                x = inputs.xs(route, level="route_ran").dropna(subset=spec["terms"])
                fitting = train[train.route_ran.eq(route) & train.nfl_id.isin(x.index)]
                model = fit(fitting, x, spec["terms"])
                actual = held[held.route_ran.eq(route)].groupby("nfl_id").adjusted_separation.mean()
                pred = predict(x.reindex(actual.index), model)
                rows.append(pred.assign(actual=actual, route_ran=route, seed=seed, fold=i).reset_index())
            print(seed, i, flush=True)
    frame = pd.concat(rows, ignore_index=True)
    assert not frame.duplicated(KEY + ["seed"]).any()
    assert frame.groupby(KEY).size().eq(2).all()
    keep = eligible(frame)
    out = Path("outputs/ber")
    out.mkdir(parents=True, exist_ok=True)
    frame.loc[~keep].to_csv(out / "training_oof_excluded.csv", index=False)
    frame.loc[keep].to_csv(out / "training_oof.csv", index=False)
    report(frame.loc[keep]).to_csv(out / "metrics.csv", float_format="%.6f", index=False)


if __name__ == "__main__":
    main()
