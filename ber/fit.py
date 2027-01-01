"""Refit the hierarchical fixed slopes using training receivers only."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from separation_outputs import load_separation
from .score import MODELS


def mixed(g, x):
    # Apply inverse covariance to all design columns and response at once.
    # Rows sorted by WR and game make group sums contiguous.
    wr = g.nfl_id.to_numpy()
    start = np.r_[0, 1+np.flatnonzero(np.diff(wr))]
    game = np.r_[0, 1+np.flatnonzero((np.diff(wr)!=0) | (np.diff(g.game_id)!=0))]
    count = np.diff(np.r_[game, len(g)])
    rid = np.repeat(np.arange(len(start)), np.diff(np.r_[start,len(g)]))
    gid = np.repeat(np.arange(len(game)), count)
    a = np.column_stack([x, g.adjusted_separation])
    sums = np.add.reduceat(a, game, axis=0)
    within = a.T@a - sums.T@(sums/count[:, None])
    centers = sums/count[:, None]
    first = gid[start]

    def solve(params, details=False):
        player, match, noise = params
        precision = 1/(match+noise/count)
        scale = 1+player*np.add.reduceat(precision, first)
        weighted = centers*precision[:, None]
        totals = np.add.reduceat(weighted, first, axis=0)
        cross = (within/noise + centers.T@weighted
                 - totals.T@(totals*(player/scale)[:, None]))
        info = cross[:-1,:-1]
        beta = np.linalg.solve(info, cross[:-1,-1])
        logdet = ((len(g)-len(game))*np.log(noise)+np.log(count/precision).sum()
                  + np.log(scale).sum()+np.linalg.slogdet(info)[1])
        if not details:
            return .5*(logdet+cross[-1,-1]-beta@cross[:-1,-1])
        va = (a-centers[gid])/noise + (centers[gid]-totals[rid]*(player/scale[rid,None]))*(
            precision/count)[gid,None]
        np.testing.assert_allclose(a.T@va, cross, atol=1e-7)
        blocks = np.add.reduceat(x[:,:,None]*va[:,None,:], start, axis=0)
        deleted = cross[None,:-1,:]-blocks
        leave = np.linalg.solve(deleted[:,:,:-1], deleted[:,:, -1:])[:,:,0]
        delta = leave-leave.mean(0)
        return beta, delta.T@delta*(len(start)-1)/len(start), params

    fits = [minimize(solve, init, method="L-BFGS-B", bounds=[(0,None),(0,None),(1e-7,None)],
                     options={"ftol":1e-12}) for init in [[.04,.1,3],[0,0,2],[.2,.5,2]]]
    best = min((v for v in fits if v.success), key=lambda v:v.fun)
    return solve(best.x, True)


def fit(plays, inputs, terms):
    plays = plays.sort_values(["nfl_id", "game_id"])
    a = inputs.loc[sorted(plays.nfl_id.unique()), terms]
    mu, sd = a.mean(), a.std(ddof=0)
    z = (a - mu) / sd
    design = np.column_stack([np.ones(len(plays)), z.loc[plays.nfl_id]])
    beta = mixed(plays, design)[0]
    reference = beta[0] + z.to_numpy() @ beta[1:]
    return dict(terms=terms, mean=mu.tolist(), sd=sd.tolist(), intercept=float(beta[0]),
                beta=beta[1:].tolist(), reference=sorted(reference.tolist()))


if __name__ == "__main__":
    from data_prep import df_wr, train_ids
    from .score import screened_inputs

    clean = screened_inputs(df_wr)

    training = load_separation("train")
    if set(training.nfl_id) != set(train_ids):
        raise ValueError("Unexpected training receivers")
    models = {}
    for route, model in MODELS.items():
        inputs = clean.xs(route, level="route_ran").dropna(subset=model["terms"])
        plays = training[training.route_ran.eq(route) & training.nfl_id.isin(inputs.index)]
        models[route] = fit(plays, inputs, model["terms"])
    output = Path("outputs/ber/refit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(models, indent=2, allow_nan=False) + "\n")
    print(output)
