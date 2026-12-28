"""Final holdout evaluation of the frozen nine-feature model."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from separation import model as es


def main():
    from data_prep import df_plays, train_ids, val_ids, test_ids

    train = es.training_rows(df_plays, train_ids, val_ids, test_ids)
    test = es.prepare(df_plays[df_plays.nfl_id.isin(test_ids)])
    keys = es.PLAY + ["nfl_id"]
    for file, expected in [("train_oof", train), ("validation", None)]:
        prior = pd.read_csv(es.OUTPUT / f"{file}.csv")
        if len(es.exclude_shared(prior, test)) != len(prior):
            raise ValueError("Test play overlap")
        if expected is not None and set(map(tuple, prior[keys].values)) != set(
                map(tuple, expected[keys].values)):
            raise ValueError("Training keys changed")
    frozen = CatBoostRegressor().load_model(str(es.OUTPUT / "training_only.cbm"))
    if frozen.feature_names_ != es.FEATURES or frozen.tree_count_ != 1000:
        raise ValueError("Unexpected model")
    # Verify that the saved model reproduces the earlier validation predictions.
    val = es.prepare(es.exclude_shared(df_plays[df_plays.nfl_id.isin(val_ids)], test))
    check = val.merge(prior[keys + ["expected_separation"]], on=keys,
                      how="left", validate="one_to_one")
    np.testing.assert_allclose(frozen.predict(check[es.FEATURES]), check.expected_separation)
    print(len(test), test.nfl_id.nunique(), "No receiver or play overlaps")
    models = es.models()
    models["catboost"] = frozen
    results = []
    for name, model in models.items():
        if name != "catboost":
            model.fit(train[es.FEATURES], train[es.TARGET])
        pred = model.predict(test[es.FEATURES])
        err = test[es.TARGET] - pred
        results.append(dict(model=name, **es.metrics(test[es.TARGET], pred),
                            within_one=err.abs().le(1).mean(),
                            within_two=err.abs().le(2).mean()))
        if name == "catboost":
            test["expected_separation"] = pred
            test["adjusted_separation"] = err
    table = pd.DataFrame(results)
    print(table.round(5).to_string(index=False))
    table.to_csv(es.OUTPUT / "test_metrics.csv", index=False)
    for col in ["route_ran", "team_coverage_type"]:
        bias = test.groupby(col).agg(n=("nfl_id", "size"), receivers=("nfl_id", "nunique"),
                                     bias_yards=("adjusted_separation", "mean"))
        print(bias.round(3))
        bias.to_csv(es.OUTPUT / f"test_{col}.csv")
    test[keys + es.FEATURES + [es.TARGET, "expected_separation",
                               "adjusted_separation"]].to_csv(es.OUTPUT / "test.csv", index=False)


if __name__ == "__main__":
    main()
