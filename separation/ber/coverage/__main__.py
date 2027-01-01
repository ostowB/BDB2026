"""Paired coverage comparisons. Run with python -m separation.ber.coverage."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from separation.ber.score import KEY, MODELS
from separation.model import PLAY
from .inputs import COVER, LOCAL, Y, build

HERE = Path(__file__).resolve().parent
MAN = ("COVER_0_MAN", "COVER_1_MAN", "COVER_2_MAN")
ZONE = ("COVER_2_ZONE", "COVER_3_ZONE", "COVER_4_ZONE", "COVER_6_ZONE")
TYPES = (*MAN, *ZONE, "PREVENT")
DRAWS = 10000


def collapse(frame):
    """Average predictions and residuals over eligible repeats of each play."""
    if set(frame[COVER]) - set(TYPES):
        raise ValueError("Unexpected coverage")
    keys = KEY + PLAY + [COVER]
    return frame.groupby(keys, as_index=False)[["BER", Y]].mean()


def paired(plays, minimum):
    used = plays[plays[COVER].isin(MAN + ZONE)].copy()
    used["family"] = np.where(used[COVER].isin(MAN), "man", "zone")
    if used.groupby(KEY).BER.nunique().gt(1).any():
        raise ValueError("Inconsistent BER within receiver-route")
    cells = used.groupby(KEY + ["family"])[Y].agg(["mean", "size"])
    wide = cells.unstack("family")
    keep = wide["size"].ge(minimum).all(axis=1)
    data = wide["mean"].loc[keep].join(wide["size"].add_suffix("_plays"))
    data = data.join(used.groupby(KEY).BER.first()).reset_index()
    data["gap"] = data.man - data.zone
    return data


def slopes(x, y, weights):
    """One row of weights per receiver resample."""
    totals = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, totals, out=np.zeros_like(weights, dtype=float),
                        where=totals > 0)
    centered = x - (weights @ x)[:, None]
    variance = (weights * centered**2).sum(1)
    return np.divide((weights * centered * y).sum(1), variance,
                     out=np.full(len(weights), np.nan), where=variance > 1e-12)


def interval(values):
    return np.nanpercentile(values, [2.5, 97.5])


def compare(data, sample, minimum):
    ids = sorted(data.nfl_id.unique())
    rng = np.random.default_rng(431)
    # Same resample across routes preserves overlapping receivers.
    boot = rng.multinomial(len(ids), np.ones(len(ids))/len(ids), size=DRAWS)
    draws, rows, contrasts = {}, [], []
    for route, g in data.groupby("route_ran"):
        n = len(g)
        x = (g.BER.to_numpy()-100)/15
        w = np.vstack([np.ones(n), 1-np.eye(n), boot[:, pd.Index(ids).get_indexer(g.nfl_id)]])
        result = dict(sample=sample, minimum=minimum, route=route, receivers=n,
                      man_plays=int(g.man_plays.sum()), zone_plays=int(g.zone_plays.sum()))
        for col in ["man", "zone", "gap"]:
            v = slopes(x, g[col].to_numpy(), w)
            result[col] = v[0]
            result[col+"_low"], result[col+"_high"] = interval(v[n+1:])
            if col == "gap":
                draws[route] = np.r_[v[0], v[n+1:]]
                result["omit_low"], result["omit_high"] = min(v[1:n+1]), max(v[1:n+1])
            else:
                result[col+"_r"] = g.BER.corr(g[col])
        np.testing.assert_allclose(result["man"]-result["zone"], result["gap"], atol=1e-10)
        rows.append(result)
    pooled = np.mean(list(draws.values()), axis=0)
    lo, hi = interval(pooled[1:])
    contrasts.append(dict(sample=sample, minimum=minimum, first="equal_route_mean",
                          second="zero", difference=pooled[0], low=lo, high=hi))
    for a, b in combinations(draws, 2):
        delta = draws[a]-draws[b]
        lo, hi = interval(delta[1:])
        contrasts.append(dict(sample=sample, minimum=minimum, first=a, second=b,
                              difference=delta[0], low=lo, high=hi))
    return rows, contrasts


def detail(plays, sample):
    rows = []
    for route in MODELS:
        for label in TYPES:
            g = plays[plays.route_ran.eq(route) & plays[COVER].eq(label)]
            a = g.groupby("nfl_id")[["BER", Y]].mean()
            row = dict(sample=sample, route=route, coverage=label, plays=len(g), receivers=len(a))
            if len(a) >= 10 and label != "PREVENT":
                row["r"] = a.BER.corr(a[Y])
                row["yards_per_15"] = 15 * a.BER.cov(a[Y])/a.BER.var()
            rows.append(row)
    return rows


def analyze():
    rows, contrasts, labels = [], [], []
    for sample in ["development", "validation"]:
        frame = pd.read_csv(LOCAL / f"{sample}.csv")
        plays = collapse(frame)
        labels.extend(detail(plays, sample))
        for minimum in ([1, 3, 5] if sample == "development" else [1]):
            data = paired(plays, minimum)
            if minimum == 1:
                data.to_csv(LOCAL / f"{sample}_paired.csv", index=False)
            results, diffs = compare(data, sample, minimum)
            rows.extend(results)
            contrasts.extend(diffs)
    for name, records in [("comparison", rows), ("contrasts", contrasts), ("coverages", labels)]:
        pd.DataFrame(records).to_csv(HERE/f"{name}.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    build()
    analyze()
