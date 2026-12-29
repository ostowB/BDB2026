"""Run from repo root with python -m separation.ber.reliability."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from separation_outputs import load_separation
from .features import add_components, load_combine_attempts
from .fit import fit
from .score import KEY, MODELS, eligible, predict

OUT = Path("outputs/ber/audit")
N = 2000


def sample_fit(args):
    plays, x, terms, seed = args
    ids, indices = np.unique(plays.nfl_id, return_inverse=True)
    groups = [np.flatnonzero(indices == i) for i in range(len(ids))]
    random = np.random.default_rng(seed)
    draws = []
    for _ in range(25):
        # Give repeated clusters distinct identities, keeping games nested.
        selection = random.integers(len(ids), size=len(ids))
        rows = [groups[i] for i in selection]
        boot = plays.iloc[np.concatenate(rows)].copy()
        boot["nfl_id"] = np.repeat(np.arange(len(ids)), list(map(len, rows)))
        inputs = x.loc[ids[selection]].reset_index(drop=True)
        model = fit(boot, inputs, terms)
        draws.append(predict(x, model).BER.to_numpy())
    return np.array(draws)


def bootstrap(route, plays, x, pool):
    terms = MODELS[route]["terms"]
    base = fit(plays, x, terms)
    np.testing.assert_allclose(predict(x, base).BER, x.BER_screened, atol=.01)
    tasks = [(plays[["nfl_id", "game_id", "adjusted_separation"]], x[terms],
              terms, 12000 + i) for i in range(N // 25)]
    scores = np.vstack(pool.map(sample_fit, tasks))
    np.save(OUT / f"{route}.npy", scores)
    print(route, scores.shape, flush=True)


def inputs():
    attempts = add_components(load_combine_attempts()[1])
    clean = attempts[attempts.peak_break_speed.ge(1)].rename(
        columns={"speed_retention_%": "speed_retention"})
    meta = pd.read_csv(OUT.parent / "BER_details.csv")
    cols = ["display_name", "draft_year", "BER_screened", "ber_status"]
    data = meta.set_index(KEY)[cols].join(clean.groupby(KEY).mean(numeric_only=True).drop(columns="draft_year"))
    return attempts, data.reset_index()


def main():
    OUT.mkdir(exist_ok=True)
    attempts, data = inputs()
    train = load_separation("train")
    with Pool(4) as pool:
        for route in MODELS:
            x = data[data.route_ran.eq(route)].dropna(subset=["BER_screened"]).set_index("nfl_id")
            bootstrap(route, train[train.route_ran.eq(route)], x, pool)


def ranking(x, scores):
    original = x.BER_screened.to_numpy()
    ranks = rankdata(-scores, axis=1)
    base = rankdata(-original)
    table = x[["display_name", "route_ran", "draft_year", "BER_screened"]].copy()
    table["rank"] = base
    table["top_quarter_frequency"] = (ranks <= np.ceil(len(x)/4)).mean(0)
    for label, values in [("BER", scores), ("rank", ranks)]:
        for q in [2.5, 50, 97.5]:
            table[f"{label}_p{q:g}"] = np.percentile(values, q, axis=0)
    rho = np.corrcoef(np.vstack([base, ranks]))[0, 1:]
    pairs = []
    for i in np.flatnonzero(abs(original - 125) <= 3):
        for j in np.flatnonzero(abs(original - 110) <= 3):
            diff = scores[:, i] - scores[:, j]
            pairs.append(dict(route=x.route_ran.iloc[0], higher=x.display_name.iloc[i],
                              lower=x.display_name.iloc[j], high=original[i], low=original[j],
                              ahead=(diff > 0).mean(), gap_low=np.percentile(diff, 2.5),
                              gap_high=np.percentile(diff, 97.5)))
    summary = dict(route=x.route_ran.iloc[0], n=len(x),
                   rho_p05=np.percentile(rho,5), rho_median=np.median(rho),
                   rho_p95=np.percentile(rho,95),
                   median_width=(table["BER_p97.5"]-table["BER_p2.5"]).median(),
                   median_rank_width=(table["rank_p97.5"]-table["rank_p2.5"]).median())
    return table.reset_index(), pd.DataFrame(pairs), summary


def motion(attempts, data):
    from segmentation.route_segmentation import segment_route
    from .features import measure_window
    rows = []
    for a in attempts.itertuples():
        _, points, _ = segment_route(a.dir, a.s, a.x, a.route_ran)
        if not points:
            continue
        i, j = points[0]-1, points[-1]
        for di, dj in [(0,0), (-1,0), (1,0), (0,-1), (0,1)]:
            u, v = i+di, j+dj
            if not 0 <= u < v < len(a.s)-1:
                continue
            m = measure_window(a, u, v)
            if not m:
                continue
            m["speed_retention"] = m.pop("speed_retention_%")
            m.update(nfl_id=a.nfl_id, route_ran=a.route_ran, attempt_id=a.Index,
                     start=u, end=v, start_shift=di, end_shift=dj,
                     depth_yd=a.x[u]-a.x[0], exit_05_yd_s=a.s[v+5] if v+5<len(a.s) else np.nan,
                     distance_yd=np.hypot(np.diff(a.x[u:v+1]), np.diff(a.y[u:v+1])).sum())
            rows.append(m)
    frames = pd.DataFrame(rows)
    base = frames.query("start_shift == 0 and end_shift == 0")
    review = data[data.ber_status.ne("OK")].copy()
    review["extreme_inputs"] = ""
    changes, movement, repeats = [], [], []
    for route, model in MODELS.items():
        terms = model["terms"]
        flagged = review[review.route_ran.eq(route)]
        for k, row in flagged.iterrows():
            z = (row[terms].to_numpy(float)-model["mean"])/model["sd"]
            review.loc[k,"extreme_inputs"] = ", ".join(
                f"{term} {value:+.2f} SD" for term,value in zip(terms,z) if abs(value)>4)
        x = data[data.route_ran.eq(route)].dropna(subset=["BER_screened"]).set_index("nfl_id")
        valid = base[base.route_ran.eq(route) & base.peak_break_speed.ge(1)]
        valid = valid[valid.nfl_id.isin(x.index)]
        g = valid.groupby("nfl_id")
        for receiver, reps in g:
            if len(reps) != 2:
                continue
            scores = predict(reps, model)
            repeats.append(dict(route=route, nfl_id=receiver,
                                display_name=x.at[receiver, "display_name"],
                                first=scores.BER.iloc[0], second=scores.BER.iloc[1],
                                beyond_4sd=scores.ber_max_abs_z.gt(4).any(),
                                abs_gap=abs(scores.BER.iloc[0]-scores.BER.iloc[1])))
        metrics = ["depth_yd","exit_05_yd_s","break_duration","turn","entry","bend2","speed_retention"]
        observed = g[metrics].mean().join(x.BER_screened)
        for label, sample in [("low", observed.nsmallest(len(x)//4,"BER_screened")),
                              ("high", observed.nlargest(len(x)//4,"BER_screened"))]:
            movement.append(dict(route=route, group=label, n=len(sample),
                                 n_exit=sample.exit_05_yd_s.count(), **sample.mean()))
        for shifts, shifted in frames[frames.attempt_id.isin(valid.attempt_id)].groupby(
                ["start_shift","end_shift"]):
            group = shifted.groupby("nfl_id")
            vals = group[terms].mean().reindex(x.index)
            pred = predict(vals, model)
            pred["delta"] = pred.BER - x.BER_screened
            pred["usable"] = (group.size().reindex(x.index).eq(g.size().reindex(x.index))
                              & group.peak_break_speed.min().reindex(x.index).ge(1)
                              & pred.ber_max_abs_z.le(4) & pred.BER.notna())
            if shifts == (0,0):
                np.testing.assert_allclose(pred.delta, 0, atol=1e-5)
                continue
            for term, coef, sd in zip(terms, model["beta"], model["sd"]):
                pred["points_"+term] = (vals[term]-x[term])*coef*15/sd/np.std(model["reference"])
            changes.append(pred.assign(route_ran=route, start_shift=shifts[0], end_shift=shifts[1],
                                       display_name=x.display_name).reset_index())
    cols = KEY + ["display_name","ber_status","BER_screened","extreme_inputs"]
    review[cols].merge(base,on=KEY,how="left").to_csv(OUT/"flags.csv",index=False)
    pd.DataFrame(repeats).to_csv(OUT/"repeats.csv", index=False)
    shifts = pd.concat(changes)
    shifts.to_csv(OUT/"sensitivity.csv", index=False)
    summary = shifts.assign(abs_delta=shifts.delta.abs()).groupby(KEY).agg(
        max_abs_shift=("abs_delta","max"), all_shifts_usable=("usable","all"))
    ratings = pd.read_csv(OUT/"ratings.csv").join(summary, on=KEY)
    ratings.to_csv(OUT/"ratings.csv", index=False)
    pd.DataFrame(movement).to_csv(OUT/"movement.csv",index=False)


def reports():
    attempts, data = inputs()
    tables, comparisons, summaries = [], [], []
    for route in MODELS:
        x = data[data.route_ran.eq(route)].dropna(subset=["BER_screened"]).set_index("nfl_id")
        table, pairs, summary = ranking(x, np.load(OUT/f"{route}.npy"))
        summaries.append(summary)
        tables.append(table)
        comparisons.append(pairs)
    pd.concat(tables).sort_values(["route_ran","rank"]).to_csv(OUT/"ratings.csv", index=False)
    pd.concat(comparisons).to_csv(OUT/"pairs.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT/"stability.csv", index=False)
    motion(attempts, data)

def calibration(frame, label, route):
    # Resample receivers jointly across CV repeats, holding OOF predictions fixed.
    a = frame.sort_values(["nfl_id","seed"])
    n = a.nfl_id.nunique()
    assert not a.duplicated(["nfl_id", "seed"]).any()
    rng = np.random.default_rng(431)
    idx = np.vstack([np.arange(n), rng.integers(n, size=(5000,n))])
    # Each WR has unit total weight even when a fold-specific screen removes one repeat.
    def moment(values):
        return values.groupby(a.nfl_id).mean().to_numpy()[idx].mean(axis=1)

    y = moment(a.actual)
    stats = dict(route=route, sample=label, n=n, model_per15=np.std(MODELS[route]["reference"]))
    for key, values in [("per15", (a.BER-100)/15), ("yard_slope", a.ber_predicted_yards)]:
        x = moment(values)
        variance = moment(values**2) - x**2
        covariance = moment(values * a.actual) - x*y
        slopes = np.divide(covariance, variance, out=np.full_like(x, np.nan),
                           where=variance > 1e-14)
        stats[key] = slopes[0]
        stats[key+"_low"], stats[key+"_high"] = np.nanpercentile(slopes[1:], [2.5,97.5])
        stats[key+"_intercept"] = y[0]-slopes[0]*x[0]
    return stats


def outcomes():
    _, data = inputs()
    train, val = load_separation("train"), load_separation("validation")
    assert set(train.nfl_id).isdisjoint(val.nfl_id)
    assert train.team_coverage_type.nunique() == 8
    cv = pd.read_csv(OUT.parent/"training_oof.csv")
    assert set(cv.nfl_id) <= set(train.nfl_id)
    cv = cv.loc[eligible(cv)]
    rows, bins, classes, held = [], [], [], []
    for route, model in MODELS.items():
        x = data[data.route_ran.eq(route)].dropna(subset=["BER_screened"]).set_index("nfl_id")
        g = train[train.route_ran.eq(route)].join(x.draft_year,on="nfl_id")
        assert g.draft_year.notna().all()
        for year, test in g.groupby("draft_year"):
            other = g[g.draft_year.ne(year)]
            shared = pd.MultiIndex.from_frame(test[["game_id","play_id"]])
            other = other[~pd.MultiIndex.from_frame(other[["game_id","play_id"]]).isin(shared)]
            spec = fit(other,x,model["terms"])
            actual = test.groupby("nfl_id").adjusted_separation.mean()
            pred = predict(x.loc[actual.index],spec)
            baseline = other.groupby("nfl_id").adjusted_separation.mean().mean()
            yards = pred.ber_predicted_yards
            held.append(pred.assign(actual=actual,year=year,route=route,baseline=baseline).reset_index())
            classes.append(dict(route=route,year=year,n=len(actual),n_train=other.nfl_id.nunique(),
                                r=yards.corr(actual),mae=(actual-yards).abs().mean(),
                                mean_mae=(actual-baseline).abs().mean(),
                                beyond_4sd=pred.ber_max_abs_z.gt(4).sum()))
        target = val[val.route_ran.eq(route)].groupby("nfl_id").adjusted_separation.mean()
        valid = predict(x.loc[x.index.intersection(target.index)], model).assign(actual=target,seed=0)
        for label, frame in [("development",cv[cv.route_ran.eq(route)]),
                             ("validation",valid.reset_index())]:
            rows.append(calibration(frame,label,route))
            by_wr = frame.groupby("nfl_id")[["BER","actual","ber_predicted_yards"]].mean()
            for band, b in by_wr.groupby(pd.cut(by_wr.BER,[-np.inf,90,110,np.inf]),observed=True):
                bins.append(dict(route=route,sample=label,band=str(band),n=len(b),**b.mean()))
    for name, table in [("calibration",rows),("bands",bins),("classes",classes)]:
        pd.DataFrame(table).to_csv(OUT/f"{name}.csv",index=False)
    pd.concat(held).to_csv(OUT/"class_predictions.csv",index=False)


if __name__ == "__main__":
    main()
    reports()
    outcomes()
