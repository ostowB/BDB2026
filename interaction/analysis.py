"""Does BER matter more at high RSCR, overall and by coverage?

The primary model and every check below were fixed before any estimate was seen.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from ber.coverage.__main__ import MAN, TYPES, ZONE
from ber.score import KEY, MODELS
from separation_outputs import ACTUAL
from .model import COVER, Y, ClusterFit, design, prepare, scaling

HERE = Path(__file__).resolve().parent
OUTLIER = 3.0
MIN_RECEIVERS = 20  # Fewer receivers cannot support a slope that depends on another rating.
MAIN = ["b", "r", "br"]


def load():
    """Training and validation plays with RSCR rebuilt from the current code."""
    from data_prep import SPLITS, df_plays, df_wr, player_combine
    from ber.analysis import build_play_table
    from rscr.calc_rscr import ratings

    # Never pass the test receivers, so their outcomes are not even joined.
    splits = {name: SPLITS[name] for name in ["train", "validation"]}
    plays = build_play_table(df_plays, df_wr, player_combine, splits, ratings.reset_index())
    if set(plays.nfl_id) & set(SPLITS["test"]):
        raise ValueError("Test receivers in the analysis")
    return plays


def fit_main(data, outcome=Y, weights=None, controls=True):
    return ClusterFit(design(data, data[MAIN], controls), data[outcome], data.nfl_id, weights)


def cells(data, labels):
    """Separate BER, RSCR and interaction slopes for each label."""
    return pd.concat([data[MAIN].where(labels.eq(name), 0.).add_suffix(f":{name}")
                      for name in labels.unique()], axis=1)


def size(data):
    return dict(plays=len(data), receivers=data.nfl_id.nunique())


def overall(data):
    model = fit_main(data)
    rows = [dict(quantity=label, **model.contrast(weights)) for label, weights in [
        ("BER slope at average RSCR", {"b": 1}),
        ("RSCR slope at average BER", {"r": 1}),
        ("BER x RSCR interaction", {"br": 1}),
        ("BER slope at low RSCR (-1 SD)", {"b": 1, "br": -1}),
        ("BER slope at high RSCR (+1 SD)", {"b": 1, "br": 1})]]
    power = student.ppf(.975, model.dof) + student.ppf(.8, model.dof)
    extra = dict(p=model.wild_p([{"br": 1}]), detectable=power * model.contrast({"br": 1})["se"])
    return model, pd.DataFrame(rows), extra


def curvature(data):
    """Quadratic RSCR, then separate levels and BER slopes for thirds of RSCR."""
    terms = data[MAIN].assign(r2=data.r**2, br2=data.b * data.r**2)
    model = ClusterFit(design(data, terms), data[Y], data.nfl_id)
    tests = dict(level=model.wild_p([{"r2": 1}]), slope=model.wild_p([{"br2": 1}]),
                 joint=model.wild_p([{"r2": 1}, {"br2": 1}]))
    rows = [dict(quantity="RSCR squared", **model.contrast({"r2": 1})),
            dict(quantity="BER x RSCR squared", **model.contrast({"br2": 1}))]

    ratings = data.drop_duplicates(KEY).set_index(KEY)
    ranks = ratings.groupby(level="route_ran").r.rank(pct=True)
    third = pd.cut(ranks, [0, 1/3, 2/3, 1], labels=["low", "middle", "high"]).astype(str)
    label = data[KEY].join(third.rename("third"), on=KEY).third
    groups = ["low", "middle", "high"]
    terms = pd.concat([data.b.where(label.eq(g), 0.).rename(f"b:{g}") for g in groups]
                      + [label.eq(g).astype(float).rename(f"level:{g}") for g in ["low", "high"]],
                      axis=1)
    model = ClusterFit(design(data, terms), data[Y], data.nfl_id)
    thirds = []
    for g in groups:
        level = model.contrast({f"level:{g}": 1}) if g != "middle" else {}
        thirds.append(dict(third=g, **size(data[label.eq(g)]), **model.contrast({f"b:{g}": 1}),
                           **{f"level_{k}": v for k, v in level.items()}))
    return pd.DataFrame(rows), tests, pd.DataFrame(thirds)


def by_coverage(data):
    """All eight labels keep their own slopes. PREVENT is fitted but never interpreted."""
    model = ClusterFit(design(data, cells(data, data[COVER])), data[Y], data.nfl_id)
    rows = []
    for name in TYPES:
        row = dict(coverage=name, **size(data[data[COVER].eq(name)]))
        if name != "PREVENT" and row["receivers"] >= MIN_RECEIVERS:
            row.update(model.contrast({f"br:{name}": 1}))
            for when, sign in [("low_rscr", -1), ("high_rscr", 1)]:
                row[f"ber_{when}"] = model.contrast(
                    {f"b:{name}": 1, f"br:{name}": sign})["estimate"]
        rows.append(row)
    table = pd.DataFrame(rows)
    used = table.loc[table.estimate.notna(), "coverage"].tolist()
    p = model.wild_p([{f"br:{name}": 1, f"br:{used[0]}": -1} for name in used[1:]])

    family = data[COVER].map({**dict.fromkeys(MAN, "man"), **dict.fromkeys(ZONE, "zone")})
    pooled = data[family.notna()].reset_index(drop=True)
    family = family.dropna().reset_index(drop=True)
    model = ClusterFit(design(pooled, cells(pooled, family)), pooled[Y], pooled.nfl_id)
    families = [dict(family=name, **size(pooled[family.eq(name)]),
                     **model.contrast({f"br:{name}": 1})) for name in ["man", "zone"]]
    gap = {"br:man": 1, "br:zone": -1}
    families.append(dict(family="man minus zone", **size(pooled), **model.contrast(gap)))
    return table, p, pd.DataFrame(families), model.wild_p([gap])


def checks(data, validation):
    """The same interaction under other reasonable choices."""
    rows = []

    def add(label, frame, **options):
        model = fit_main(frame, **options)
        rows.append(dict(check=label, **size(frame), **model.contrast({"br": 1})))

    add("Primary model", data)
    add("Equal total weight per receiver", data,
        weights=1 / data.groupby("nfl_id").nfl_id.transform("size"))
    add("Without athletic controls", data, controls=False)
    add("Raw separation instead of adjusted", data, outcome=ACTUAL)
    extreme = data[["b", "r"]].abs().gt(OUTLIER).any(axis=1)
    add(f"Without ratings beyond {OUTLIER:g} SD", data[~extreme].reset_index(drop=True))
    for route in MODELS:
        add(f"{route.title()} only", data[data.route_ran.eq(route)].reset_index(drop=True))
    # Twelve receivers cannot support five receiver-level controls.
    add("Validation receivers, no athletic controls", validation, controls=False)
    extreme = validation[["b", "r"]].abs().gt(OUTLIER).any(axis=1)
    add(f"Validation, without ratings beyond {OUTLIER:g} SD",
        validation[~extreme].reset_index(drop=True), controls=False)
    omitted = [fit_main(data[data.nfl_id.ne(i)].reset_index(drop=True)).contrast({"br": 1})["estimate"]
               for i in data.nfl_id.unique()]
    return pd.DataFrame(rows), (min(omitted), max(omitted))


def interval(row, prefix=""):
    if pd.isna(row.get(prefix + "estimate", np.nan)):
        return "Not estimated"
    return "{:+.3f} ({:+.3f} to {:+.3f})".format(
        *(row[prefix + c] for c in ["estimate", "low", "high"]))


def markdown(headers, rows):
    rule = ["---"] + ["---:"] * (len(headers) - 1)
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [headers, rule, *rows])


def reading(row):
    if row["low"] > 0:
        return "BER mattered **more** at high RSCR. The interval excludes zero."
    if row["high"] < 0:
        return "BER mattered **less** at high RSCR. The interval excludes zero."
    return "**Unresolved.** The interval includes zero, so the data fit both a stronger and a weaker BER effect at high RSCR."


def report(results):
    main, extra = results["main"], results["extra"]
    key = main.set_index("quantity").loc["BER x RSCR interaction"]
    quad, tests, thirds = results["curvature"]
    cover, cover_p, families, family_p = results["coverage"]
    table, omitted = results["checks"]
    sample = results["sample"]
    text = f"""# BER x RSCR results

Generated by `python -m interaction`. Do not edit by hand. See [README.md](README.md) for the design.

All numbers are yards of adjusted separation with 95% receiver-clustered intervals. One unit of BER or RSCR is one training SD within a route. Sample: {sample['plays']:,} plays by {sample['receivers']} training receivers. {results['dropped']} plays had no RSCR and were left out.

## Main answer

{reading(key)}

{markdown(["Quantity", "Yards"], [[r.quantity, interval(r._asdict())] for r in main.itertuples()])}

Wild cluster bootstrap p = {extra['p']:.3f} for the interaction. An interaction would need to be about {extra['detectable']:.3f} yards for this sample to detect it 80% of the time.

![BER slope by RSCR, and interaction by coverage](interaction.png)

## Is more consistency always better?

{markdown(["Curve term", "Yards"], [[r.quantity, interval(r._asdict())] for r in quad.itertuples()])}

A negative first term means the RSCR benefit levels off or reverses. A negative second term means the same for the boost RSCR gives BER. Bootstrap p = {tests['level']:.3f}, {tests['slope']:.3f} and {tests['joint']:.3f} jointly.

{markdown(["RSCR third", "Plays", "Receivers", "Separation vs middle third", "BER slope"],
          [[r.third, f"{r.plays:,}", r.receivers,
            "Reference" if r.third == "middle" else interval(r._asdict(), "level_"),
            interval(r._asdict())] for r in thirds.itertuples()])}

Receivers can appear in different thirds for different routes.

## By coverage

{markdown(["Coverage", "Plays", "Receivers", "Interaction", "BER slope, low RSCR", "BER slope, high RSCR"],
          [[r.coverage, f"{r.plays:,}", r.receivers, interval(r._asdict()),
            *("" if pd.isna(v) else f"{v:+.3f}" for v in [r.ber_low_rscr, r.ber_high_rscr])]
           for r in cover.itertuples()])}

Joint bootstrap test that the estimated interactions are equal: p = {cover_p:.3f}. With seven intervals, one can exclude zero by chance, so read the joint test first.

{markdown(["Coverage family", "Plays", "Receivers", "Interaction"],
          [[r.family, f"{r.plays:,}", r.receivers, interval(r._asdict())] for r in families.itertuples()])}

Bootstrap p = {family_p:.3f} for the man minus zone difference.

## Does the answer depend on our choices?

{markdown(["Check", "Plays", "Receivers", "Interaction"],
          [[r.check, f"{r.plays:,}", r.receivers, interval(r._asdict())] for r in table.itertuples()])}

Removing one training receiver at a time moves the primary estimate between {omitted[0]:+.3f} and {omitted[1]:+.3f}. Intervals for the 12 validation receivers are unreliable and likely too narrow.
"""
    (HERE / "RESULTS.md").write_text(text, encoding="utf-8", newline="\n")


def plot(model, data, cover):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue, grid = "#0b0b0b", "#52514e", "#2a78d6", "#e1e0d9"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    ratings = data.drop_duplicates(KEY).r
    x = np.linspace(*ratings.quantile([.05, .95]), 60)
    line = pd.DataFrame([model.contrast({"b": 1, "br": value}) for value in x])
    left.fill_between(x, line.low, line.high, color=blue, alpha=.15, lw=0)
    left.plot(x, line.estimate, color=blue, lw=2)
    left.set(xlabel="RSCR, SDs from average (right = more similar stems)",
             ylabel="Yards per 1 SD of BER")
    left.set_title("Effect of BER at each level of RSCR", loc="left", color=ink)

    shown = cover[cover.estimate.notna()].iloc[::-1]
    spots = np.arange(len(shown))
    right.hlines(spots, shown.low, shown.high, color=blue, lw=2)
    right.plot(shown.estimate, spots, "o", color=blue, ms=8, mec="white", mew=1.5)
    right.set_yticks(spots, [f"{c.replace('_', ' ').title()} (n={n:,})"
                             for c, n in zip(shown.coverage, shown.plays)])
    right.set(xlabel="Interaction, yards (right = BER matters more at high RSCR)")
    right.set_title("BER x RSCR interaction by coverage", loc="left", color=ink)
    left.axhline(0, color=muted, lw=1)
    right.axvline(0, color=muted, lw=1)
    for axis in (left, right):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=muted)
        axis.xaxis.label.set_color(muted)
        axis.yaxis.label.set_color(muted)
        axis.set_axisbelow(True)
    left.grid(axis="y", color=grid, lw=.8)
    right.grid(axis="x", color=grid, lw=.8)
    fig.supxlabel("Bands and bars are 95% receiver-clustered intervals.", fontsize=9, color=muted)
    fig.savefig(HERE / "interaction.png", dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def main():
    plays = load()
    missing = plays.RSCR.isna()
    train = plays[plays.split.eq("train") & ~missing]
    scale = scaling(train)
    data = prepare(train, scale)
    validation = prepare(plays[plays.split.eq("validation") & ~missing], scale)
    model, table, extra = overall(data)
    results = dict(main=table, extra=extra, sample=size(data),
                   dropped=int((missing & plays.split.eq("train")).sum()),
                   curvature=curvature(data), coverage=by_coverage(data),
                   checks=checks(data, validation))
    report(results)
    plot(model, data, results["coverage"][0])
    print((HERE / "RESULTS.md").read_text(encoding="utf-8"))
