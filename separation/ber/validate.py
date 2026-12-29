"""Development CV for separation BER. Refit the context model inside each split."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from separation.model import cat_model, exclude_shared, FEATURES, CATEGORIES, TARGET
from separation_outputs import load_separation
from .fit import fit
from .score import MODELS, predict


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


def main():
    from data_prep import player_combine, train_ids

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
                x = player_combine[player_combine.route_ran.eq(route)].set_index("nfl_id")
                model = fit(train[train.route_ran.eq(route)], x, spec["terms"])
                actual = held[held.route_ran.eq(route)].groupby("nfl_id").adjusted_separation.mean()
                pred = predict(x.loc[actual.index], model)
                rows.append(pred.assign(actual=actual, route_ran=route, seed=seed, fold=i).reset_index())
            print(seed, i, flush=True)
    frame = pd.concat(rows, ignore_index=True)
    key = ["nfl_id", "route_ran"]
    assert not frame.duplicated(key + ["seed"]).any() and frame.groupby(key).size().eq(2).all()
    reports = []
    for route, g in frame.groupby("route_ran"):
        error = g.ber_predicted_yards - g.actual
        reports.append(dict(route=route, receivers=g.nfl_id.nunique(),
                            r=g.ber_predicted_yards.corr(g.actual), mae=error.abs().mean(),
                            rmse=np.sqrt((error ** 2).mean())))
    out = Path("outputs/ber")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "training_oof.csv", index=False)
    pd.DataFrame(reports).to_csv(out / "metrics.csv", float_format="%.6f", index=False)


if __name__ == "__main__":
    main()
