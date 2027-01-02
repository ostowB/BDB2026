"""Check how far RSCR can be trusted. Run from repo root with python -m rscr.reliability.

Every check calls the current rscr.calc_rscr functions, so rerunning after a
change to RSCR measures the new version. No NFL outcomes are read.
"""
from multiprocessing import Pool
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from ber.features import BER_ROUTES, measure
from segmentation.route_segmentation import FRAME_SECONDS
from . import calc_rscr as rscr

OUT = Path("outputs/rscr/audit")
DRAWS = 2000
CHUNKS = 4  # Splits the resampling draws between workers.
WORKERS = 4
NFL_ROUTES = sorted(set(BER_ROUTES.values()))
FRAMES = ["time", "x", "y", "s", "a", "dis", "dir"]
CHANNELS, KEYS = rscr.CHANNELS, rscr.KEYS
START_SHIFTS = {"start 0.1 s later": 1, "start 0.3 s later": 3}
END_SHIFTS = {"break 0.1 s earlier": -1, "break 0.1 s later": 1}


def rated_attempts():
    return rscr.df_stems[rscr.df_stems.nfl_id.isin(rscr.player_ids)].reset_index(drop=True)


# Scenario copies. Each altered receiver gets a new ID outside the training set,
# so altered and original scores share exactly the same training averages.
def score_copies(attempts, copies):
    """Score altered receivers. copies is a list of (label dict, attempts frame)."""
    frames, labels = [], []
    for number, (label, frame) in enumerate(copies, 1):
        frames.append(frame.assign(nfl_id=-number))
        labels.append({**label, "copy": -number})
    everyone = pd.concat([attempts.assign(end_shift=0), *frames], ignore_index=True)
    everyone["end_shift"] = everyone.end_shift.fillna(0).astype(int)
    receivers = np.r_[rscr.player_ids, [label["copy"] for label in labels]]
    with shifted_breaks():
        scores = rscr.calculate_rscr(everyone, receivers, rscr.train_ids)
    original = scores.loc[scores.index.get_level_values("nfl_id") > 0, "RSCR"]
    pd.testing.assert_series_equal(original, rscr.ratings.RSCR.reindex(original.index))
    labels = pd.DataFrame(labels)
    wanted = pd.MultiIndex.from_frame(labels[["copy", "route_ran"]])
    return labels.assign(RSCR=scores.RSCR.reindex(wanted).to_numpy()).drop(columns="copy")


def move_boundary(segments, shift):
    """Move the stem/break boundary by whole frames, leaving unbroken routes alone."""
    stem, turn, leave = segments
    boundary = len(stem) + shift
    if not turn or not shift or not 1 < boundary < len(stem) + len(turn) + len(leave):
        return segments
    frames = stem + turn + leave
    finish = max(boundary, len(stem) + len(turn))
    return [frames[:boundary], frames[boundary:finish], frames[finish:]]


def shifted_breaks():
    """Let stem_profile honour each attempt's end_shift column."""
    profile, segment = rscr.stem_profile, rscr.segment_route
    shift = 0

    def shifted_segment(*args, **kwargs):
        return move_boundary(segment(*args, **kwargs), shift)

    def shifted_profile(row):
        nonlocal shift
        shift = row.end_shift
        return profile(row)

    return patch.multiple(rscr, stem_profile=shifted_profile, segment_route=shifted_segment)


# 1. Which ratings rest on questionable inputs?
def inputs(attempts):
    """Describe each attempt's stem and break without changing any score."""
    rows = []
    for row in attempts.itertuples():
        stem, turn, _ = rscr.segment_route(row.dir, row.s, row.x, row.route_ran)
        speed = np.asarray(row.s)
        moving = np.flatnonzero(speed >= rscr.START_SPEED_YPS)
        end = stem[-1]
        rows.append(dict(
            nfl_id=row.nfl_id, route_ran=row.route_ran, attempt=row.attempt,
            no_break=row.route_ran != "GO" and not turn,
            slow_break=bool(turn) and measure(row).get("peak_break_speed", 0) < 1,
            stem_yd=row.x[end] - row.x[0], stem_s=end * FRAME_SECONDS,
            slow_start_s=(moving[0] if len(moving) else len(speed)) * FRAME_SECONDS,
            top_stem_speed=speed[stem].max(),
        ))
    return pd.DataFrame(rows)


def screen(ratings, measured):
    by_route = measured.groupby(KEYS)
    table = ratings[["RSCR", "rscr_pairs"]].copy()
    table["largest_z"] = ratings[CHANNELS].abs().max(axis=1)
    table[["no_break", "slow_break"]] = by_route[["no_break", "slow_break"]].any()
    table["attempts"] = by_route.size()
    full = table.groupby("route_ran").rscr_pairs.transform("max")
    table["missing_pair"] = table.rscr_pairs < full
    table["over_4_sd"] = table.largest_z > 4
    checks = ["no_break", "slow_break", "over_4_sd", "missing_pair"]
    table["flagged"] = table[checks].any(axis=1)
    counts = table.groupby("route_ran")[checks + ["flagged"]].sum()
    counts.insert(0, "rated", table.groupby("route_ran").size())
    return table, counts


# 2. Would another attempt give the same score?
def repeat_scores(attempts):
    """Score the first and last attempt separately. Other routes stay unchanged."""
    copies = []
    for (receiver, route), tries in attempts.groupby(KEYS):
        if len(tries) < 2:
            continue
        tries = tries.sort_values("attempt")
        others = attempts[attempts.nfl_id.eq(receiver) & attempts.route_ran.ne(route)]
        for which, row in [("first", tries.iloc[:1]), ("last", tries.iloc[-1:])]:
            copies.append((dict(nfl_id=receiver, route_ran=route, which=which),
                           pd.concat([others, row])))
    scores = score_copies(attempts, copies)
    table = scores.pivot(index=KEYS, columns="which", values="RSCR").dropna().reset_index()
    return table.assign(gap=table["last"] - table["first"])


def mark_bad(repeats, measured):
    """Mark routes where any attempt has no break or a barely moving one."""
    bad = (measured.no_break | measured.slow_break).groupby([measured[k] for k in KEYS]).any()
    return repeats.join(bad.rename("bad_recording"), on=KEYS)


def repeat_summary(repeats, spread, draws=5000):
    """Correlation and typical error between attempts, with receiver resampling."""
    rng = np.random.default_rng(12)
    rows = []
    clean = repeats[~repeats.bad_recording]
    samples = [("every repeat", repeats), ("clean recordings", clean),
               *((f"clean {route}", g) for route, g in clean.groupby("route_ran"))]
    for name, g in samples:
        row = dict(sample=name, n=len(g), median_gap=g.gap.abs().median(),
                   over_1_point=(g.gap.abs() > 1).sum(),
                   single_attempt_sd=np.sqrt((g.gap ** 2).mean() / 2),
                   receiver_sd=spread.get(name.removeprefix("clean "), np.nan))
        if len(g) >= 10:
            by_receiver = list(g.groupby("nfl_id")[["first", "last"]])
            boot = []
            for _ in range(draws):
                picks = rng.integers(len(by_receiver), size=len(by_receiver))
                values = np.vstack([by_receiver[i][1].to_numpy() for i in picks])
                boot.append(np.corrcoef(values.T)[0, 1])
            row.update(r=g["first"].corr(g["last"]), r_low=np.nanpercentile(boot, 2.5),
                       r_high=np.nanpercentile(boot, 97.5),
                       spearman=spearmanr(g["first"], g["last"])[0])
        rows.append(row)
    return pd.DataFrame(rows)


# 3. How firm are the ranks?
def capture_pairs(attempts):
    """Return the unstandardized pair distances used by calculate_rscr."""
    seen = []
    original = rscr.standardize

    def record(data, groups, training_ids):
        seen.append(data.copy())
        return original(data, groups, training_ids)

    with patch.object(rscr, "standardize", record):
        rscr.calculate_rscr(attempts, rscr.player_ids, rscr.train_ids)
    return seen[0]


def rate_pairs(pairs, training_ids):
    """The scoring steps after distances are measured."""
    scored = pairs.copy()
    scored[CHANNELS] = -rscr.standardize(pairs, ["first", "second"], training_ids)
    routes, _ = rscr.average_pairs(scored.dropna(subset=CHANNELS))
    routes["RSCR"] = rscr.standardize(routes, ["route_ran"], training_ids).mean(axis=1, skipna=False)
    return routes.set_index(KEYS).RSCR


def resample_training(pairs, draws, seed):
    """Redraw the training receivers that define average and spread."""
    rng = np.random.default_rng(seed)
    base = rate_pairs(pairs, rscr.train_ids)
    published = rscr.ratings.RSCR.dropna()
    # Fails if calculate_rscr gains a step that rate_pairs does not copy.
    pd.testing.assert_series_equal(base.sort_index(), published.sort_index(), check_names=False)
    groups = {receiver: frame for receiver, frame in pairs.groupby("nfl_id")}
    training = np.array([i for i in rscr.train_ids if i in groups])
    scores = []
    for _ in range(draws):
        clones = [groups[i].assign(nfl_id=-k)
                  for k, i in enumerate(rng.choice(training, len(training)), 1)]
        boot = rate_pairs(pd.concat([pairs, *clones], ignore_index=True),
                          -np.arange(1, len(clones) + 1))
        scores.append(boot.reindex(published.index).to_numpy())
    return pd.DataFrame(scores, columns=published.index)


def rerun_scores(ratings, repeats, draws=DRAWS):
    """Move each score by an observed between-attempt gap, sized to its route.

    Few routes were repeated, so gaps are divided by their route's spread,
    pooled, then multiplied by the spread of the route being simulated.
    """
    rng = np.random.default_rng(99)
    spread = ratings.groupby("route_ran").std()
    gaps = (repeats.gap / repeats.route_ran.map(spread)).to_numpy()
    shape = (draws, len(ratings))
    noise = rng.choice(gaps, shape) * rng.choice([-1, 1], shape)
    noise *= ratings.index.get_level_values("route_ran").map(spread).to_numpy()
    return pd.DataFrame(ratings.to_numpy() + noise, columns=ratings.index)


def ranking(ratings, scores):
    """Rank ranges for one route. Rank 1 is the most consistent."""
    ranks = rankdata(-scores.to_numpy(), axis=1)
    base = rankdata(-ratings.to_numpy())
    top = int(np.ceil(len(ratings) / 4))
    low, high = np.percentile(ranks, [2.5, 97.5], axis=0)
    table = pd.DataFrame(dict(
        RSCR=ratings, rank=base, rank_low=low, rank_high=high,
        score_low=np.percentile(scores, 2.5, axis=0),
        score_high=np.percentile(scores, 97.5, axis=0),
        top_quarter_frequency=(ranks <= top).mean(axis=0)))
    rho = [np.corrcoef(base, draw)[0, 1] for draw in ranks]
    summary = dict(n=len(ratings),
                   median_score_width=(table.score_high - table.score_low).median(),
                   median_rank_width=np.median(high - low),
                   spearman_median=np.median(rho), spearman_p05=np.percentile(rho, 5),
                   top_quarter_stays=table.top_quarter_frequency[base <= top].mean())
    return table, summary


def lead_survival(ratings, scores, route, gaps=(.5, 1, 2), tolerance=.1):
    """How often the higher of two receivers stays ahead in the same draw."""
    values, draws = ratings.to_numpy(), scores.to_numpy()
    difference = values[:, None] - values
    rows = []
    for gap in gaps:
        i, j = np.nonzero(abs(difference - gap) <= tolerance)
        if len(i):
            rows.append(dict(route=route, gap=gap, n_pairs=len(i),
                             stays_ahead=(draws[:, i] > draws[:, j]).mean()))
    return rows


# 4. Do the parts of RSCR agree with each other?
def alpha(table):
    """Cronbach's alpha. One means the columns all measure the same thing."""
    k = table.shape[1]
    return k / (k - 1) * (1 - table.var().sum() / table.sum(axis=1).var())


def agreement(ratings, pairs, attempts):
    channels, partners = [], []
    scored = pairs.copy()
    scored[CHANNELS] = -rscr.standardize(pairs, ["first", "second"], rscr.train_ids)
    scored["score"] = scored[CHANNELS].mean(axis=1, skipna=False)
    for route in NFL_ROUTES:
        x = ratings.xs(route, level="route_ran").dropna(subset=["RSCR"])
        r = x[CHANNELS].corr()
        row = dict(route=route, n=len(x), alpha=alpha(x[CHANNELS]),
                   path_acceleration=r.loc["original", "acceleration"],
                   path_velocity=r.loc["original", "velocity"],
                   acceleration_velocity=r.loc["acceleration", "velocity"])
        for channel in CHANNELS:
            rest = x[[c for c in CHANNELS if c != channel]].mean(axis=1)
            row[f"rank_without_{channel}"] = spearmanr(x.RSCR, rest)[0]
        channels.append(row)

        # Keep the same route comparisons that average_pairs gives this route.
        allowed = {}
        for partner in rscr.ROUTES:
            if partner == route:
                continue
            first, second = sorted([route, partner])
            g = scored[scored["first"].eq(first) & scored["second"].eq(second)]
            used, _ = rscr.average_pairs(g) if len(g) else (pd.DataFrame(columns=KEYS), None)
            if used.route_ran.eq(route).any():
                allowed[partner] = g.set_index("nfl_id").score
        table = pd.DataFrame(allowed).dropna()
        names = list(table)
        for a, first in enumerate(names):
            for second in names[a + 1:]:
                partners.append(dict(route=route, comparison=f"vs {first} / vs {second}",
                                     n=len(table), r=table[first].corr(table[second]),
                                     spearman=spearmanr(table[first], table[second])[0]))
    dropped = []
    for partner in rscr.ROUTES:
        kept = rscr.calculate_rscr(attempts[attempts.route_ran.ne(partner)],
                                   rscr.player_ids, rscr.train_ids).RSCR
        for route in NFL_ROUTES:
            both = pd.DataFrame(dict(a=ratings.RSCR, b=kept)).xs(route, level="route_ran").dropna()
            # Identical scores mean this route never used the dropped drill.
            if len(both) and not np.allclose(both.a, both.b):
                dropped.append(dict(route=route, dropped=partner, n=len(both),
                                    spearman=spearmanr(both.a, both.b)[0],
                                    median_shift=(both.a - both.b).abs().median()))
    return pd.DataFrame(channels), pd.DataFrame(partners), pd.DataFrame(dropped)


# 5. Do scores carry over between draft classes?
def classes(attempts, ratings):
    """Rescore each class against training receivers from the other classes."""
    year = attempts.groupby("nfl_id").draft_year.first()
    rows = []
    for held in sorted(year.unique()):
        others = [i for i in rscr.train_ids if year[i] != held]
        scores = rscr.calculate_rscr(attempts, rscr.player_ids, others).RSCR
        for route in NFL_ROUTES:
            both = pd.DataFrame(dict(a=ratings.RSCR, b=scores)).xs(route, level="route_ran").dropna()
            both = both[both.index.map(year) == held]
            rows.append(dict(route=route, year=held, n=len(both), mean_RSCR=both.a.mean(),
                             median_RSCR=both.a.median(),
                             mean_vs_other_classes=both.b.mean(),
                             spearman=spearmanr(both.a, both.b)[0],
                             median_shift=(both.a - both.b).abs().median()))
    return pd.DataFrame(rows)


def class_share(attempts, ratings):
    """Share of score variation that is just the difference between class averages."""
    year = attempts.groupby("nfl_id").draft_year.first()
    rows = []
    for route in NFL_ROUTES:
        x = ratings.xs(route, level="route_ran").dropna(subset=["RSCR"])[CHANNELS + ["RSCR"]]
        between = x.groupby(x.index.map(year)).transform("mean").var(ddof=0)
        rows.append(dict(route=route, n=len(x), **(between / x.var(ddof=0))))
    return pd.DataFrame(rows)


# 6. What if the recording or break were timed slightly differently?
def timing(attempts, ratings):
    copies = []
    for (receiver, route), tries in attempts.groupby(KEYS):
        if route not in NFL_ROUTES or pd.isna(ratings.RSCR.get((receiver, route))):
            continue
        others = attempts[attempts.nfl_id.eq(receiver) & attempts.route_ran.ne(route)]
        for scenario, shift in END_SHIFTS.items():
            copies.append((dict(nfl_id=receiver, route_ran=route, scenario=scenario),
                           pd.concat([others, tries.assign(end_shift=shift)])))
        for scenario, frames in START_SHIFTS.items():
            late = tries.copy()
            for field in FRAMES:
                late[field] = [values[frames:] for values in late[field]]
            copies.append((dict(nfl_id=receiver, route_ran=route, scenario=scenario),
                           pd.concat([others, late])))
    table = score_copies(attempts, copies)
    table = table.join(ratings.RSCR.rename("original"), on=KEYS)
    table["shift"] = table.RSCR - table.original
    rows = []
    for (route, scenario), g in table.groupby(["route_ran", "scenario"]):
        g = g.dropna(subset=["RSCR"])
        # Each receiver is moved alone, so compare with everyone else's original score.
        field = ratings.RSCR.xs(route, level="route_ran").dropna()
        places = [abs((field.drop(w) > new).sum() - (field.drop(w) > old).sum())
                  for w, new, old in zip(g.nfl_id, g.RSCR, g.original)]
        rows.append(dict(route=route, scenario=scenario, n=len(g),
                         median_shift=g["shift"].abs().median(),
                         p90_shift=g["shift"].abs().quantile(.9),
                         over_half_point=(g["shift"].abs() > .5).sum(),
                         median_places=np.median(places)))
    return table, pd.DataFrame(rows)


# 7. What do high and low scorers look like?
def movement(ratings, measured):
    columns = ["stem_yd", "stem_s", "slow_start_s", "top_stem_speed"]
    averages = measured.groupby(KEYS)[columns].mean().join(ratings.RSCR).dropna(subset=["RSCR"])
    rows = []
    for route in NFL_ROUTES:
        x = averages.xs(route, level="route_ran")
        size = len(x) // 4
        for group, g in [("lowest quarter", x.nsmallest(size, "RSCR")),
                         ("highest quarter", x.nlargest(size, "RSCR"))]:
            rows.append(dict(route=route, group=group, n=size, **g.mean()))
        rho = {c: spearmanr(x[c], x.RSCR)[0] for c in columns}
        rows.append(dict(route=route, group="Spearman with RSCR", n=len(x), **rho))
    return pd.DataFrame(rows)


def run(job):
    """Run one independent check. Workers rebuild the inputs on import."""
    name, seed = job
    attempts, ratings = rated_attempts(), rscr.ratings.dropna(subset=["RSCR"])
    if name == "resample":
        return resample_training(capture_pairs(attempts), DRAWS // CHUNKS, seed)
    if name == "repeats":
        return repeat_scores(attempts)
    if name == "agreement":
        return agreement(ratings, capture_pairs(attempts), attempts)
    return {"classes": classes, "timing": timing}[name](attempts, ratings)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    attempts = rated_attempts()
    ratings = rscr.ratings.dropna(subset=["RSCR"])
    reports = {}

    jobs = [("timing", 0), *(("resample", 2027 + i) for i in range(CHUNKS)),
            ("agreement", 0), ("classes", 0), ("repeats", 0)]
    with Pool(WORKERS) as pool:
        results = pool.map(run, jobs, chunksize=1)
    (shifted, timing_table), *resampled, parts, class_table, repeats = results

    measured = inputs(attempts)
    flags, counts = screen(ratings, measured)
    flags.to_csv(OUT / "flags.csv")
    reports["1_inputs"] = counts.reset_index()

    repeats = mark_bad(repeats, measured)
    repeats.to_csv(OUT / "repeats.csv", index=False)
    reports["2_repeats"] = repeat_summary(repeats, ratings.groupby("route_ran").RSCR.std())

    clean = repeats[~repeats.bad_recording]
    simulations = {"new training group": pd.concat(resampled, ignore_index=True),
                   "everyone runs again": rerun_scores(ratings.RSCR, clean)}
    tables, summaries, leads = [], [], []
    for source, scores in simulations.items():
        for route in NFL_ROUTES:
            chosen = ratings.index[ratings.index.get_level_values("route_ran") == route]
            x, draws = ratings.RSCR.loc[chosen], scores[chosen]
            table, summary = ranking(x, draws)
            tables.append(table.assign(source=source))
            summaries.append(dict(source=source, route=route, **summary))
            if source == "everyone runs again":
                leads += lead_survival(x, draws, route)
    pd.concat(tables).to_csv(OUT / "ranks.csv")
    reports["3_ranks"] = pd.DataFrame(summaries)
    reports["3_leads"] = pd.DataFrame(leads)

    reports.update(zip(["4_channels", "4_comparisons", "4_dropped_drill"], parts))
    reports["5_classes"] = class_table
    reports["5_class_share"] = class_share(attempts, ratings)
    reports["6_timing"] = timing_table
    shifted.to_csv(OUT / "timing_by_receiver.csv", index=False)
    reports["7_movement"] = movement(ratings, measured)

    for name, table in reports.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main()
