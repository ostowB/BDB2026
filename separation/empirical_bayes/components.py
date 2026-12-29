"""Training-only associations. Run python -m separation.empirical_bayes.components."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from separation.empirical_bayes.model import KEY, estimate
from separation_outputs import load_separation

DEST = Path(__file__).parent / "results"
COMPONENTS = ["angular_speed", "shorter_duration", "speed_retention"]


def training_rows():
    from data_prep import player_combine, train_ids

    scores = pd.read_csv(DEST / "receiver_routes.csv").query("split == 'train'")
    if set(scores.nfl_id) != set(train_ids):
        raise ValueError("Training split changed")
    reference = estimate(load_separation("train"), pd.read_csv(DEST / "parameters.csv"))
    columns = ["raw_mean", "eb_estimate", "n_plays", "n_games", "reliability"]
    pd.testing.assert_frame_equal(scores.set_index(KEY)[columns].sort_index(),
                                  reference.set_index(KEY)[columns].sort_index())
    rows = scores.merge(player_combine, on=KEY, how="left", validate="one_to_one")
    rows["angular_speed"] = rows.angular_velo.abs()
    rows["shorter_duration"] = -rows.break_duration
    grouped = rows.groupby("route_ran")[COMPONENTS]
    scaled = (rows[COMPONENTS] - grouped.transform("mean")) / grouped.transform("std", ddof=0)
    if not np.isfinite(scaled).all().all():
        raise ValueError("Missing or constant component")
    return rows.join(scaled.add_prefix("z_"))


def analyze(rows):
    results = []
    rng = np.random.default_rng(42)
    for route, group in rows.groupby("route_ran"):
        y = group.eb_estimate.to_numpy()
        null = rng.permuted(np.tile(y - y.mean(), (50000, 1)), axis=1)
        for component in COMPONENTS:
            x = group["z_" + component]
            corr = x.corr(group.eb_estimate)
            loo = [x.drop(i).corr(group.eb_estimate.drop(i)) for i in group.index]
            null_r = null @ x.to_numpy() / (len(x) * y.std())
            p = (1 + (abs(null_r) >= abs(corr)).sum()) / (1 + len(null_r))
            enough = group.n_plays >= 20
            results.append(dict(route=route, component=component, receivers=len(x),
                                raw_mean_r=x.corr(group.raw_mean), eb_r=corr,
                                spearman=spearmanr(x, y).statistic, loo_min=min(loo),
                                loo_max=max(loo), n20=enough.sum(),
                                eb_r20=x[enough].corr(group.loc[enough, "eb_estimate"]),
                                permutation_p=p))
    table = pd.DataFrame(results)
    ordered = table.permutation_p.sort_values()
    table["holm_p"] = (ordered * np.arange(len(table), 0, -1)).cummax().clip(upper=1)
    return table


if __name__ == "__main__":
    train = training_rows()
    result = analyze(train)
    train.to_csv(DEST / "component_inputs.csv", index=False)
    result.to_csv(DEST / "component_correlations.csv", index=False)
    print(result.round(4).to_string(index=False))
