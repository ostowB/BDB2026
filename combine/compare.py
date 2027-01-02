"""Do BER and RSCR predict NFL separation better than ordinary Combine numbers?

Everything learned (expected separation, BER weights, RSCR scaling, imputation,
ridge penalty) is fitted without the receivers being predicted. Test receivers
are never loaded into the comparison.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ber.fit import fit as fit_ber
from ber.score import KEY, MODELS, TERMS, eligible, predict, screened_inputs
from ber.validate import folds, receiver_weights, score
from separation.model import CATEGORIES, PLAY
from separation_outputs import load_separation

SEEDS = [43, 97]  # The same repeated five-fold split as ber.validate
Y = "adjusted_separation"
BASIC = ["forty", "combine_height", "combine_weight"]
DRILLS = BASIC + ["three_cone", "short_shuttle"]
PENALTIES = np.r_[np.logspace(0, 5, 21), np.inf]  # inf ignores every feature
MIN_PLAYS = 10
DRAWS = 10_000
REPORTS = Path(__file__).resolve().parent
LOCAL = Path("outputs/combine")

# name: (features, whether each route gets its own slopes)
SETS = {
    "route average": ([], False),
    "combine": (BASIC, False),
    "ber": (["BER"], False),
    "rscr": (["RSCR"], False),
    "ber + rscr": (["BER", "RSCR"], False),
    "combine + ber": (BASIC + ["BER"], False),
    "combine + rscr": (BASIC + ["RSCR"], False),
    "combine + ber + rscr": (BASIC + ["BER", "RSCR"], False),
    "combine + ber x rscr": (BASIC + ["BER", "RSCR", "BER_x_RSCR"], False),
    "raw movement": (TERMS, True),
    "all five drills": (DRILLS, False),
    "all five drills + ber + rscr": (DRILLS + ["BER", "RSCR"], False),
    "combine, by route": (BASIC, True),
    "combine + ber + rscr, by route": (BASIC + ["BER", "RSCR"], True),
}
# (richer model, model it must beat)
CONTRASTS = [
    ("combine", "route average"),
    ("ber", "route average"),
    ("rscr", "route average"),
    ("ber + rscr", "combine"),
    ("combine + ber", "combine"),
    ("combine + rscr", "combine"),
    ("combine + ber + rscr", "combine"),
    ("combine + ber x rscr", "combine + ber + rscr"),
    ("all five drills + ber + rscr", "all five drills"),
    ("combine + ber + rscr, by route", "combine, by route"),
]


# 1. Separation residuals that never saw the held-out receivers.
def nested_residuals(data):
    """Training-side residuals for every outer fold, cached because CatBoost is slow."""
    text = data[PLAY + ["nfl_id", "separation_at_pass_forward"]].to_csv(index=False)
    stamp = hashlib.sha256(text.encode()).hexdigest()[:12]
    cache = LOCAL / f"nested_residuals_{stamp}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    parts = []
    for seed in SEEDS:
        for fold, (train, _) in enumerate(folds(data, seed)):
            # Same inner folds as ber.validate, so its saved scores can be checked.
            for inner, held in folds(train, seed + 10 + fold):
                parts.append(held[PLAY + ["nfl_id"]].assign(
                    seed=seed, fold=fold, **{Y: score(inner, held)}))
            print(f"Expected separation: repeat {seed}, fold {fold + 1} of 5", flush=True)
    frame = pd.concat(parts, ignore_index=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    return frame


def development_splits():
    """Yield each outer fold with clean residuals on both sides."""
    data = load_separation("train")
    for col in CATEGORIES:
        data[col] = data[col].astype(str)
    saved = pd.read_csv("outputs/ber/coverage/development.csv")
    nested = nested_residuals(data)
    keys = PLAY + ["nfl_id"]
    for seed in SEEDS:
        for fold, (train, held) in enumerate(folds(data, seed)):
            parts = []
            for side, source in [(train, nested), (held, saved)]:
                rows = source.loc[source.seed.eq(seed) & source.fold.eq(fold), keys + [Y]]
                # Saved held-out plays omit receivers whose BER failed the range check.
                parts.append(side.drop(columns=Y).merge(rows, on=keys, validate="one_to_one"))
            if len(parts[0]) != len(train):
                raise ValueError("Incomplete training residuals")
            yield seed, fold, parts[0], parts[1]


# 2. Ratings refitted for one split.
def ber_scores(fitting, inputs, receivers):
    rows = []
    for route, spec in MODELS.items():
        x = inputs.xs(route, level="route_ran").dropna(subset=spec["terms"])
        plays = fitting[fitting.route_ran.eq(route) & fitting.nfl_id.isin(x.index)]
        model = fit_ber(plays, x, spec["terms"])
        pred = predict(x.loc[x.index.isin(receivers)], model)
        rows.append(pred.loc[eligible(pred), ["BER"]].assign(route_ran=route).reset_index())
    return pd.concat(rows, ignore_index=True)


def summarize(plays):
    return plays.groupby(KEY, as_index=False).agg(
        actual=(Y, "mean"), variance=(Y, "var"), n_plays=(Y, "size"))


def split_tables(train, held, inputs, rscr, drills, seed):
    """One row per receiver and route, keeping only rows with both ratings."""
    if set(train.nfl_id) & set(held.nfl_id):
        raise ValueError("Receiver overlap")
    # Cross-fit training BER. Otherwise it would look better than it is on new receivers.
    parts = []
    for group, (inner, out) in enumerate(folds(train, seed)):
        parts.append(ber_scores(inner, inputs, out.nfl_id.unique()).assign(group=group))
    scores = [pd.concat(parts), ber_scores(train, inputs, held.nfl_id.unique())]
    tables = []
    for plays, ber in zip([train, held], scores):
        frame = summarize(plays).merge(ber, on=KEY, validate="one_to_one")
        frame = frame.merge(rscr, on=KEY, how="left", validate="one_to_one")
        frame = frame.merge(inputs.reset_index(), on=KEY, validate="one_to_one")
        frame = frame.merge(drills, on="nfl_id", how="left", validate="many_to_one")
        tables.append(frame.dropna(subset=["RSCR"]).reset_index(drop=True))
    return tables


# 3. A small ridge regression with a free average for each route.
def reliability_weights(frame):
    """Trust a receiver's average more when it comes from more plays."""
    enough = frame.n_plays.gt(1)
    freedom = frame.n_plays[enough] - 1
    noise = np.average(frame.variance[enough], weights=freedom)
    centered = frame.actual - frame.groupby("route_ran").actual.transform("mean")
    skill = max((centered**2).mean() - (noise / frame.n_plays).mean(), 0.01 * noise)
    weight = 1 / (skill + noise / frame.n_plays)
    return (weight / weight.mean()).to_numpy()


def design(train, held, features, by_route, weight):
    """Impute and scale within route using training rows only."""
    base = [f for f in features if f != "BER_x_RSCR"]
    blocks = []
    for frame in [train, held]:
        blocks.append(pd.DataFrame(0.0, index=frame.index, columns=base))
    for route in MODELS:
        here = train.route_ran.eq(route).to_numpy()
        source = train.loc[here, base]
        fill = source.median()
        source = source.fillna(fill)
        w = weight[here]
        mean = np.average(source, axis=0, weights=w)
        sd = np.sqrt(np.average((source - mean)**2, axis=0, weights=w))
        sd[sd == 0] = 1
        for frame, block in zip([train, held], blocks):
            rows = frame.route_ran.eq(route)
            block.loc[rows] = ((frame.loc[rows, base].fillna(fill) - mean) / sd).to_numpy()
    result = []
    for frame, block in zip([train, held], blocks):
        if "BER_x_RSCR" in features:
            block["BER_x_RSCR"] = block.BER * block.RSCR
        if by_route:
            # Raw movement uses only the measurements BER uses on that route.
            block = pd.DataFrame({
                (route, f): block[f].where(frame.route_ran.eq(route), 0)
                for route, spec in MODELS.items() for f in features
                if f not in TERMS or f in spec["terms"]})
        result.append(block.to_numpy(float).reshape(len(frame), -1))
    return result


def ridge(train, held, features, by_route, penalties):
    """Predictions for each penalty. Route averages are never penalized."""
    weight = reliability_weights(train)
    x, new = design(train, held, features, by_route, weight)
    y = train.actual.to_numpy()
    offset = np.zeros(len(held))
    x, y, new = x.copy(), y.copy(), new.copy()
    for route in MODELS:
        here = train.route_ran.eq(route).to_numpy()
        there = held.route_ran.eq(route).to_numpy()
        x_mean = np.average(x[here], axis=0, weights=weight[here])
        y_mean = np.average(y[here], weights=weight[here])
        x[here] -= x_mean
        new[there] -= x_mean
        y[here] -= y_mean
        offset[there] = y_mean
    gram, cross = (x.T * weight) @ x, (x.T * weight) @ y
    out = []
    for penalty in penalties:
        if np.isinf(penalty) or not len(cross):
            out.append(offset)
        else:
            out.append(offset + new @ np.linalg.solve(gram + penalty * np.eye(len(cross)), cross))
    return np.array(out)


def choose_penalty(train, features, by_route):
    """Grouped cross-validation inside the training receivers."""
    loss = np.zeros(len(PENALTIES))
    for group in sorted(train.group.unique()):
        out = train.group.eq(group)
        held = train[out]
        pred = ridge(train[~out], held, features, by_route, PENALTIES)
        weight = reliability_weights(train)[out.to_numpy()]
        loss += ((pred - held.actual.to_numpy())**2) @ weight
    # Ties go to the largest penalty, meaning the simplest model.
    return PENALTIES[len(loss) - 1 - np.argmin(loss[::-1])]


def evaluate(train, held):
    rows = held[KEY + ["n_plays", "actual"]].copy()
    chosen = {}
    for name, (features, by_route) in SETS.items():
        penalty = choose_penalty(train, features, by_route) if features else np.inf
        rows[name] = ridge(train, held, features, by_route, [penalty])[0]
        chosen[name] = penalty
    return rows, chosen


# 4. Every receiver counts once, however many routes or plays he has.
def metrics(frame, sample):
    w = receiver_weights(frame).to_numpy()
    y = frame.actual.to_numpy()
    base = np.average((y - frame["route average"])**2, weights=w)
    rows = []
    for name in SETS:
        pred = frame[name].to_numpy()
        mse = np.average((y - pred)**2, weights=w)
        rows.append(dict(
            sample=sample, model=name, receivers=frame.nfl_id.nunique(),
            mae=np.average(abs(y - pred), weights=w), rmse=np.sqrt(mse),
            # Share of error removed compared with guessing the route average.
            skill_vs_route_average=1 - mse / base))
    return rows


def contrasts(frame, sample, rng):
    """Paired receiver bootstrap. Positive means the richer model misses by less."""
    rows = []
    n = frame.nfl_id.nunique()
    draws = rng.integers(n, size=(DRAWS, n))
    for model, baseline in CONTRASTS:
        gain = (frame.actual - frame[baseline]).abs() - (frame.actual - frame[model]).abs()
        by_wr = gain.groupby(frame.nfl_id).mean().to_numpy()
        low, high = np.percentile(by_wr[draws].mean(axis=1), [2.5, 97.5])
        rows.append(dict(sample=sample, model=model, baseline=baseline, receivers=n,
                         mae_reduction=by_wr.mean(), low=low, high=high,
                         receivers_improved=(by_wr > 0).mean()))
    return rows


def combine_numbers(attempts):
    """Combine results from the same year as the receiver's drills."""
    years = attempts[["nfl_id", "draft_year"]].drop_duplicates()
    table = pd.read_csv("nfl-big-data-bowl-2027/combine_results.csv",
                        usecols=["nfl_id", "draft_year", *DRILLS])
    return years.merge(table, on=["nfl_id", "draft_year"], how="left",
                       validate="one_to_one").drop(columns="draft_year")


def check_saved_ber(held, seed):
    """Refitted scores must equal the scores saved by python -m ber.validate."""
    saved = pd.read_csv("outputs/ber/training_oof.csv")
    check = held.merge(saved[saved.seed.eq(seed)], on=KEY, how="left",
                       suffixes=("", "_saved"), validate="one_to_one")
    np.testing.assert_allclose(check.BER, check.BER_saved, atol=0.05)
    np.testing.assert_allclose(check.actual, check.actual_saved, atol=1e-6)


def main():
    from data_prep import df_stems, df_wr, train_ids, val_ids
    from rscr.calc_rscr import calculate_rscr

    known = np.r_[train_ids, val_ids]
    inputs = screened_inputs(df_wr)
    inputs = inputs[inputs.index.get_level_values("nfl_id").isin(known)]
    drills = combine_numbers(df_wr)

    def run(train, held, seed):
        # RSCR is rescaled on this split's training receivers.
        ratings = calculate_rscr(df_stems, known, train.nfl_id.unique())
        tables = split_tables(train, held, inputs, ratings.reset_index()[KEY + ["RSCR"]],
                              drills, seed)
        return tables[1], *evaluate(*tables)

    parts, penalties = [], []
    for seed, fold, train, held in development_splits():
        table, rows, chosen = run(train, held, seed)
        check_saved_ber(table, seed)
        parts.append(rows.assign(seed=seed, fold=fold))
        penalties.append(dict(seed=seed, fold=fold, **chosen))
    samples = {"development": pd.concat(parts, ignore_index=True)}
    _, rows, chosen = run(load_separation("train"), load_separation("validation"), SEEDS[0])
    samples["validation"] = rows.assign(seed=0, fold=0)
    penalties.append(dict(seed=0, fold=0, **chosen))

    scores, gaps = [], []
    rng = np.random.default_rng(2027)
    for label, frame in samples.items():
        cuts = {label: frame,
                f"{label}, {MIN_PLAYS}+ plays": frame[frame.n_plays.ge(MIN_PLAYS)]}
        if label == "development":
            cuts |= {f"{label}, {route}": g for route, g in frame.groupby("route_ran")}
        for name, cut in cuts.items():
            scores += metrics(cut, name)
            gaps += contrasts(cut, name, rng)
    scores, gaps = pd.DataFrame(scores), pd.DataFrame(gaps)
    LOCAL.mkdir(parents=True, exist_ok=True)
    pd.concat(samples, names=["sample"]).reset_index("sample").to_csv(
        LOCAL / "predictions.csv", index=False)
    pd.DataFrame(penalties).to_csv(LOCAL / "penalties.csv", index=False)
    scores.to_csv(REPORTS / "metrics.csv", index=False, float_format="%.4f")
    gaps.to_csv(REPORTS / "contrasts.csv", index=False, float_format="%.4f")
    coverage = drills[drills.nfl_id.isin(known)][DRILLS].notna().mean()
    print("\nShare of receivers with each Combine number\n", coverage.round(2).to_string())
    for label in samples:
        print(f"\n{label}\n", scores[scores["sample"].eq(label)].round(3).to_string(index=False))
        print(gaps[gaps["sample"].eq(label)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
