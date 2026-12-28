"""Compare fixed tree-count checkpoints using receiver-grouped training folds."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.model_selection import GroupKFold

from separation import model as es

DEST = es.OUTPUT / "tuning"
STEPS = [100, 150, 200, 300, 400, 500, 700, 1000, 1250, 1500]


def candidates():
    yield dict(depth=5, learning_rate=.03, l2_leaf_reg=3., random_strength=1.)
    for d, lr, reg, noise in qmc.LatinHypercube(4, seed=42).random(12):
        yield dict(depth=3 + int(6*d), learning_rate=round(.01 * 15**lr, 5),
                   l2_leaf_reg=round(1 + 19*reg, 3), random_strength=round(5*noise, 3))


def search(params, folds, frame):
    preds = np.full((len(STEPS), len(frame)), np.nan)
    for fit, held in folds:
        model = es.cat_model().set_params(**params, iterations=max(STEPS), thread_count=1)
        model.fit(fit[es.FEATURES], fit[es.TARGET])
        for i, n in enumerate(STEPS):
            preds[i, held.index] = model.predict(held[es.FEATURES], ntree_end=n,
                                                 thread_count=1)
    rows = [dict(**params, iterations=n, **es.metrics(frame[es.TARGET], pred))
            for n, pred in zip(STEPS, preds)]
    return rows, preds


def main():
    from data_prep import df_plays, train_ids, val_ids, test_ids

    frame = es.training_rows(df_plays, train_ids, val_ids, test_ids)
    folds = []
    for i, (tr, va) in enumerate(GroupKFold(5).split(frame, groups=frame.nfl_id), 1):
        frame.loc[va, "fold"] = i
        held = frame.iloc[va]
        folds.append((es.exclude_shared(frame.iloc[tr], held), held))
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    best = np.inf
    with ThreadPoolExecutor(4) as pool:
        for rows, preds in pool.map(lambda p: search(p, folds, frame), candidates()):
            for row, pred in zip(rows, preds):
                if row["rmse"] < best:
                    best = row["rmse"]
                    winner = {k: row[k] for k in [*next(candidates()), "iterations"]}
                    frame["expected_separation"] = pred
            records.extend(rows)
            scores = pd.DataFrame(records).sort_values("rmse")
            scores.to_csv(DEST / "search.csv", index=False)
            print(len(records), best, flush=True)
    print(scores.head().to_string(index=False))
    y = frame[es.TARGET]
    frame["adjusted_separation"] = y - frame.expected_separation
    frame[es.PLAY + ["nfl_id", "fold", *es.FEATURES, es.TARGET,
                     "expected_separation", "adjusted_separation"]].to_csv(
                         DEST / "train_oof.csv", index=False)
    for col in ["fold", "route_ran", "team_coverage_type"]:
        table = pd.DataFrame([dict(group=k, n=len(g), **es.metrics(
            g[es.TARGET], g.expected_separation)) for k, g in frame.groupby(col)])
        table.to_csv(DEST / f"{col}.csv", index=False)
        print(table.round(5))
    (DEST / "parameters.json").write_text(json.dumps(winner, indent=2))
    model = es.cat_model().set_params(**winner)
    model.fit(frame[es.FEATURES], y)
    model.save_model(str(DEST / "training_only.cbm"))


if __name__ == "__main__":
    main()
