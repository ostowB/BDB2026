"""Evaluate fixed models on validation receivers only, reserving test plays."""
import pandas as pd

from separation import model as es


def main():
    from data_prep import df_plays, train_ids, val_ids, test_ids

    train = es.training_rows(df_plays, train_ids, val_ids, test_ids)
    held = es.prepare(es.exclude_shared(df_plays[df_plays.nfl_id.isin(val_ids)],
                                        df_plays[df_plays.nfl_id.isin(test_ids)]))
    if len(es.exclude_shared(train, held)) != len(train):
        raise ValueError("Shared validation plays")
    print(len(held), held.nfl_id.nunique())
    models = es.models()
    models["five"] = es.cat_model().set_params(cat_features=es.BASE_CATEGORIES)
    results = []
    for name, model in models.items():
        cols = es.BASE_FEATURES if name == "five" else es.FEATURES
        model.fit(train[cols], train[es.TARGET])
        pred = model.predict(held[cols])
        err = held[es.TARGET] - pred
        results.append(dict(model=name, **es.metrics(held[es.TARGET], pred),
                            within_one=err.abs().le(1).mean(),
                            within_two=err.abs().le(2).mean()))
        held[name] = pred
    table = pd.DataFrame(results)
    print(table.round(5).to_string(index=False))
    es.OUTPUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(es.OUTPUT / "validation_metrics.csv", index=False)
    held["adjusted_separation"] = held[es.TARGET] - held.catboost
    held["five_error"] = held[es.TARGET] - held.five
    for col in ["route_ran", "team_coverage_type"]:
        bias = held.groupby(col).agg(n=("nfl_id", "size"),
                                     five_bias=("five_error", "mean"),
                                     nine_bias=("adjusted_separation", "mean"))
        print(bias.round(3))
        bias.to_csv(es.OUTPUT / f"validation_{col}.csv")
    held.rename(columns={"catboost": "expected_separation"})[
        es.PLAY + ["nfl_id", *es.FEATURES, es.TARGET, "expected_separation",
                   "adjusted_separation"]].to_csv(es.OUTPUT / "validation.csv", index=False)


if __name__ == "__main__":
    main()
