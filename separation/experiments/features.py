"""Paired, training-only comparison using the tuned model's original folds."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from separation import model as es

CONTEXT = es.CONTEXT
TIMING = ["dropback_duration"]
VARIANTS = {"baseline": [], **{c: [c] for c in CONTEXT},
            "all_context": CONTEXT, "timing": TIMING,
            "availability": CONTEXT + ["has_timing"],
            "all_context_timing": CONTEXT + TIMING}


def load_frame():
    from data_prep import df_plays, train_ids, val_ids, test_ids

    frame = es.training_rows(df_plays, train_ids, val_ids, test_ids)
    keys = es.PLAY + ["nfl_id"]
    saved = pd.read_csv(es.OUTPUT / "train_oof.csv")
    if len(frame) != len(saved):
        raise ValueError("Refresh baseline predictions first")
    frame = frame.merge(saved[keys + ["fold", "expected_separation"]],
                        on=keys, how="left", validate="one_to_one")
    if (frame.fold.isna().any() or frame.fold.nunique() != 5
            or frame.groupby("nfl_id").fold.nunique().max() != 1):
        raise ValueError("Invalid receiver folds")
    cols = es.PLAY + TIMING
    raw = pd.read_csv("nfl-big-data-bowl-2027/player_play.csv", usecols=cols)
    # Dropback duration is recorded mostly on blockers, shared within a play.
    timing = raw.dropna(subset=TIMING).merge(frame[es.PLAY].drop_duplicates(),
                                             on=es.PLAY)[es.PLAY + TIMING].drop_duplicates()
    frame = frame.merge(timing, on=es.PLAY, how="left", validate="many_to_one")
    frame["has_timing"] = frame.dropback_duration.notna().astype(int)
    return frame


def evaluate(item, frame, folds):
    name, extra = item
    features = es.BASE_FEATURES + extra
    cats = es.BASE_CATEGORIES + [c for c in extra if c in ("down", "offense_formation")]
    pred = np.full(len(frame), np.nan)
    scores = []
    for fold, fit, held in folds:
        model = es.cat_model().set_params(cat_features=cats, thread_count=1)
        model.fit(fit[features], fit[es.TARGET])
        pred[held.index] = model.predict(held[features], thread_count=1)
        scores.append(dict(model=name, fold=fold, **es.metrics(held[es.TARGET], pred[held.index])))
    if name == "all_context":
        np.testing.assert_allclose(pred, frame.expected_separation, atol=1e-7)
    err = frame[es.TARGET] - pred
    result = dict(model=name, **es.metrics(frame[es.TARGET], pred),
                  within_1=err.abs().le(1).mean(), within_2=err.abs().le(2).mean(),
                  folds_won=sum(s["rmse"] < es.metrics(h[es.TARGET], h.expected_separation)["rmse"] - 1e-8
                                for s, (_, _, h) in zip(scores, folds)))
    for flag, sub in err.groupby(frame.has_timing):
        result[f"rmse_timing_available_{flag}"] = np.sqrt((sub**2).mean())
    calibration = []
    for col in ["team_coverage_type", "route_ran"]:
        for group, values in err.groupby(frame[col]):
            calibration.append(dict(model=name, group=group, n=len(values), bias=values.mean()))
    return result, scores, calibration


def main():
    frame = load_frame()
    folds = [(k, es.exclude_shared(frame[frame.fold != k], held), held)
             for k, held in frame.groupby("fold")]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda item: evaluate(item, frame, folds), VARIANTS.items()))
    summary = pd.DataFrame([r for r, _, _ in results])
    print(summary.round(6).to_string(index=False))
    summary.to_csv(es.OUTPUT / "features.csv", index=False)
    for idx, name in [(1, "folds"), (2, "calibration")]:
        pd.DataFrame([row for res in results for row in res[idx]]).to_csv(
            es.OUTPUT / f"features_{name}.csv", index=False)


if __name__ == "__main__":
    main()
