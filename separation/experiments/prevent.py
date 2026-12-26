"""Refit without PREVENT, scoring identical non-PREVENT rows in the original folds."""
import numpy as np
import pandas as pd

from separation import model as es


def main():
    from data_prep import df_plays, train_ids, val_ids, test_ids

    frame = es.training_rows(df_plays, train_ids, val_ids, test_ids)
    keys = es.PLAY + ["nfl_id"]
    saved = pd.read_csv(es.OUTPUT / "train_oof.csv")
    frame = frame.merge(saved[keys + ["fold", "expected_separation"]],
                        on=keys, how="left", validate="one_to_one")
    if frame[["fold", "expected_separation"]].isna().any().any():
        raise ValueError("Rerun expected_separation.py for this split")
    prevent = frame.team_coverage_type.eq("PREVENT")
    print("PREVENT receivers:", frame.loc[prevent, "nfl_id"].nunique())
    print(frame.loc[prevent, "route_ran"].value_counts())
    for fold, held in frame.groupby("fold"):
        fit = es.exclude_shared(frame.loc[frame.fold != fold], held)
        fit = fit.loc[fit.team_coverage_type != "PREVENT"]
        scored = held.loc[held.team_coverage_type != "PREVENT"]
        model = es.cat_model().fit(fit[es.FEATURES], fit[es.TARGET])
        frame.loc[scored.index, "without_prevent"] = model.predict(scored[es.FEATURES])
    common = frame.loc[~prevent]
    results = pd.DataFrame([
        dict(fit=label, n=len(common), **es.metrics(common[es.TARGET], common[col]))
        for label, col in [("all", "expected_separation"), ("exclude PREVENT", "without_prevent")]
    ])
    print(results)
    print("Mean absolute prediction shift (yards):",
          np.abs(common.expected_separation - common.without_prevent).mean())
    results.to_csv(es.OUTPUT / "prevent_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
