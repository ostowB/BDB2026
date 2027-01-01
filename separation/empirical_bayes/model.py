"""Gaussian random intercepts for receiver and receiver-game within each route."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from separation_outputs import ADJUSTED as Y

KEY = ["nfl_id", "route_ran"]


def games(rows):
    if rows.empty or rows[KEY + ["game_id", Y]].isna().any().any() or not np.isfinite(rows[Y]).all():
        raise ValueError("Missing or non-finite measurement")
    if rows.route_ran.nunique() != 1:
        raise ValueError("Fit one route at a time")
    return rows.groupby(["nfl_id", "game_id"])[Y].agg(["size", "mean"]).reset_index()


def objective(rows):
    """Restricted negative log likelihood up to constants, using game summaries.

    Within-game contrasts have variance e. Each game mean has independent
    noise g + e/n, plus a shared receiver effect with variance t.
    """
    block = games(rows)
    ids, wr = pd.factorize(block.nfl_id)
    if len(wr) < 3 or len(block) == len(wr) or len(block) == len(rows):
        raise ValueError("Need multiple receivers, repeated games and repeated plays")
    count, y = block["size"].to_numpy(), block["mean"].to_numpy()
    within = rows[Y] - rows.groupby(["nfl_id", "game_id"])[Y].transform("mean")
    sse = float(within @ within)

    def evaluate(params):
        t, g, e = params
        precision = 1 / (g + e / count)
        total = np.bincount(ids, precision)
        centers = np.bincount(ids, precision * y) / total
        scale = 1 + t * total
        weight = total / scale
        mu = np.average(centers, weights=weight)
        quadratic = (sse / e + precision @ (y - centers[ids])**2
                     + weight @ (centers - mu)**2)
        logdet = ((len(rows) - len(block)) * np.log(e) + np.log(count).sum()
                  - np.log(precision).sum() + np.log(scale).sum())
        return .5 * (logdet + np.log(weight.sum()) + quadratic), mu

    return evaluate


def fit(training):
    result = []
    for route, rows in training.groupby("route_ran"):
        evaluate = objective(rows)
        variance = rows[Y].var()
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("Degenerate variance")
        fits = [minimize(lambda x: evaluate(x)[0], np.array(start) * variance,
                         method="L-BFGS-B", bounds=[(0, None), (0, None), (1e-9, None)],
                         options={"ftol": 1e-12}) for start in
                [(0, 0, 1), (.02, .08, .9), (.2, .2, .6)]]
        successes = [f for f in fits if f.success and np.isfinite(f.fun)]
        if not successes:
            raise RuntimeError(f"REML fit failed for {route}")
        params = min(successes, key=lambda f: f.fun).x
        t, g, e = params
        result.append(dict(route_ran=route, route_mean=evaluate(params)[1],
                           receiver_var=t, receiver_game_var=g, play_var=e,
                           training_receivers=rows.nfl_id.nunique(), training_plays=len(rows)))
    return pd.DataFrame(result)


def estimate(rows, parameters):
    """Apply frozen priors without using any other receiver's outcomes."""
    if not set(rows.route_ran).issubset(parameters.route_ran):
        raise ValueError("Unseen route")
    priors = parameters.set_index("route_ran")
    if not priors.index.is_unique:
        raise ValueError("Multiple priors for a route")
    outputs = []
    for route, group in rows.groupby("route_ran"):
        p = priors.loc[route]
        block = games(group)
        block["precision"] = 1 / (p.receiver_game_var + p.play_var / block["size"])
        block["weighted"] = block["precision"] * block["mean"]
        by_wr = block.groupby("nfl_id")
        out = by_wr.agg(n_plays=("size", "sum"), n_games=("size", "size"),
                        precision=("precision", "sum"), weighted=("weighted", "sum"))
        out["route_ran"] = route
        out["raw_mean"] = group.groupby("nfl_id")[Y].mean()
        out["game_weighted_mean"] = out.pop("weighted") / out.precision
        out["route_mean"] = p.route_mean
        signal = p.receiver_var * out.pop("precision")
        out["reliability"] = signal / (1 + signal)
        out["eb_estimate"] = p.route_mean + out.reliability * (out.game_weighted_mean - p.route_mean)
        out["conditional_sd"] = np.sqrt(p.receiver_var / (1 + signal))
        outputs.append(out.reset_index())
    return pd.concat(outputs, ignore_index=True)
