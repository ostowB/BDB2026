"""Tuned training model. All reported predictions are out of fold, in yards."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_CATEGORIES = ["team_coverage_type", "route_ran", "receiver_alignment",
              "in_motion_at_ball_snap"]
BASE_FEATURES = ["cushion", *BASE_CATEGORIES]
CONTEXT = ["down", "yards_to_go", "offense_formation", "yards_to_goal"]
FEATURES = BASE_FEATURES + CONTEXT
CATEGORIES = BASE_CATEGORIES + ["down", "offense_formation"]
TARGET = "separation_at_pass_forward"
PLAY = ["game_id", "play_id"]
OUTPUT = Path("outputs/separation")


def cat_model():
    return CatBoostRegressor(
        iterations=1000, depth=4, learning_rate=0.04645,
        l2_leaf_reg=8.178, random_strength=1.648, loss_function="RMSE",
        random_seed=42, verbose=False, cat_features=CATEGORIES,
        allow_writing_files=False,
    )


def models():
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), ["cushion", "yards_to_go", "yards_to_goal"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
    ])
    return {"mean": DummyRegressor(), "linear": make_pipeline(
        preprocess, LinearRegression()), "catboost": cat_model()}


def exclude_shared(fit, held):
    if set(fit.nfl_id) & set(held.nfl_id):
        raise ValueError("Receiver overlap")
    shared = pd.MultiIndex.from_frame(fit[PLAY]).isin(
        pd.MultiIndex.from_frame(held[PLAY]))
    return fit.loc[~shared].copy()


def training_rows(plays, train, val, test):
    a, b, c = map(set, (train, val, test))
    if a & b or a & c or b & c or a | b | c != set(plays.nfl_id):
        raise ValueError("Invalid receiver split")
    if plays.duplicated(PLAY + ["nfl_id"]).any():
        raise ValueError("Duplicate receiver-play")
    mask = plays.nfl_id.isin(a)
    frame = exclude_shared(plays[mask], plays[~mask]).reset_index(drop=True)
    return prepare(frame)


def prepare(frame):
    frame = frame.copy()
    yard = frame.yardline_number
    own = frame.yardline_side.eq(frame.possession_team)
    known = frame.yardline_side.notna() & frame.possession_team.notna()
    frame["yards_to_goal"] = yard.where(~own, 100 - yard).where(known | yard.eq(50))
    for col in CATEGORIES:
        frame[col] = frame[col].astype("string").fillna("missing").astype(str)
    return frame


def metrics(y, pred):
    return dict(rmse=np.sqrt(mean_squared_error(y, pred)),
                mae=mean_absolute_error(y, pred), r2=r2_score(y, pred),
                bias_yards=(y - pred).mean())


def cross_validate(frame):
    out = frame[PLAY + ["nfl_id", *FEATURES, TARGET]].copy()
    out["fold"] = 0
    scores = []
    cv = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(cv.split(frame, groups=frame.nfl_id), 1):
        held = frame.iloc[va]
        fit = exclude_shared(frame.iloc[tr], held)
        if out.loc[va, "fold"].any():
            raise ValueError("Repeated evaluation row")
        out.loc[va, "fold"] = fold
        for name, model in models().items():
            model.fit(fit[FEATURES], fit[TARGET])
            pred = model.predict(held[FEATURES])
            out.loc[va, name] = pred
            scores.append(dict(model=name, fold=fold, n=len(held), fit_n=len(fit),
                               **metrics(held[TARGET], pred)))
    if (out.fold == 0).any() or out.groupby("nfl_id").fold.nunique().max() != 1:
        raise ValueError("Incomplete or overlapping evaluation folds")
    for name in models():
        scores.append(dict(model=name, fold="pooled", n=len(out),
                           **metrics(out[TARGET], out[name])))
    out = out.rename(columns={"catboost": "expected_separation"})
    out["adjusted_separation"] = out[TARGET] - out.expected_separation
    return out, pd.DataFrame(scores)


def main():
    from data_prep import COVERAGE_TYPES, df_plays, train_ids, val_ids, test_ids

    if set(df_plays.team_coverage_type) != set(COVERAGE_TYPES):
        raise ValueError("Unexpected coverage levels")
    frame = training_rows(df_plays, train_ids, val_ids, test_ids)
    print("Matched, training before and after shared-play exclusion:",
          len(df_plays), df_plays.nfl_id.isin(train_ids).sum(), len(frame))
    print("Training receivers:", frame.nfl_id.nunique())
    out, scores = cross_validate(frame)
    print(scores.round(4).to_string(index=False))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "metrics.csv", index=False)
    out.to_csv(OUTPUT / "train_oof.csv", index=False)
    out["prediction_bin"] = pd.qcut(out.expected_separation, 10, duplicates="drop")
    for cols in [["route_ran"], ["team_coverage_type"],
                 ["route_ran", "team_coverage_type"], ["prediction_bin"]]:
        table = out.groupby(cols, observed=True).agg(
            n=(TARGET, "size"), receivers=("nfl_id", "nunique"),
            actual=(TARGET, "mean"), predicted=("expected_separation", "mean"),
            bias_yards=("adjusted_separation", "mean"))
        table.to_csv(OUTPUT / ("_".join(cols) + ".csv"))
        if len(cols) == 1:
            print(table.round(3))
    # For future unseen receivers only. Never use for training-row residuals.
    fitted = cat_model().fit(frame[FEATURES], frame[TARGET])
    fitted.save_model(str(OUTPUT / "training_only.cbm"))


if __name__ == "__main__":
    main()
