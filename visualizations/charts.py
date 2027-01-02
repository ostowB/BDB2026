"""One function per figure. Each returns a Matplotlib figure, or an animation."""
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

from data_prep import COVERAGE_TYPES
from segmentation.route_segmentation import FRAME_SECONDS, segment_route
from separation_outputs import load_separation
from visualizations import data
from visualizations.style import (BLUE, CONTEXT, INK, MUTED, ORANGE, PHASES,
                                  ROUTE_COLORS, ROUTE_NAMES, SEQUENTIAL, VIOLET, frame, plt)

# Set to False once the five RSCR fixes are merged, then regenerate.
RSCR_PRELIMINARY = True
# Training receivers near the bottom and top of the Out and Curl RSCR rankings. That held
# on main and on each of the five fix branches. Check again after the fixes merge.
LOW_RSCR, HIGH_RSCR = "Brian Thomas", "Xavier Hutchinson"
EXAMPLE = "Puka Nacua"
BER_ROUTES = ["SLANT", "OUT", "HITCH"]
SOURCE = "Source: Big Data Bowl 2027 tracking data. "
BOOTSTRAPS, SEED = 2000, 42


def receiver(name):
    rows = data.attempts()
    rows = rows[rows.display_name.eq(name)]
    if rows.nfl_id.nunique() != 1:
        raise ValueError(f"Expected one training receiver named {name}")
    return rows


def first_attempt(name, route):
    rows = receiver(name)
    return next(rows[rows.route_ran.eq(route)].sort_values("attempt").itertuples())


def combine_path(row):
    """Yards sideways and upfield, turned so that the receiver runs up the page."""
    return -(np.asarray(row.y) - row.y[0]), np.asarray(row.x) - row.x[0]


def through_break(row, extra=5):
    """Frames from the start until half a second after the break. Later jogging is dropped."""
    _, turn, _ = segment_route(row.dir, row.s, row.x, row.route_ran)
    return slice(0, turn[-1] + 1 + extra) if turn else slice(None)


def route_guide():
    notes = {
        "SLANT": "A step or two upfield, then\na diagonal cut across the field.",
        "OUT": "Run upfield, then cut flat\ntoward the near sideline.",
        "HITCH": "Run upfield, stop, and turn\nback toward the quarterback.",
        "GO": "Run straight and keep going.\nThere is no break to rate.",
    }
    fig, axes = plt.subplots(1, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    rows = data.attempts()
    missing = 0
    for ax, (route, text) in zip(axes, notes.items()):
        group = [row for row in rows[rows.route_ran.eq(route)].itertuples()
                 if route == "GO" or segment_route(row.dir, row.s, row.x, route)[1]]
        missing += rows.route_ran.eq(route).sum() - len(group)
        for row in group:
            keep = through_break(row)
            side, up = combine_path(row)
            ax.plot(side[keep], up[keep], color=CONTEXT, lw=0.8, alpha=0.55)
        row = first_attempt(EXAMPLE, route)
        side, up = (values[through_break(row)] for values in combine_path(row))
        ax.plot(side, up, color=BLUE, lw=3)
        ax.plot(0, 0, "o", ms=9, color=INK, mec="white", mew=1.5, zorder=5)
        ax.set_title(f"{ROUTE_NAMES[route]}", fontsize=14, weight="bold", loc="left", pad=46)
        ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
        ax.text(0.97, 0.02, f"{len(group)} attempts", transform=ax.transAxes, ha="right",
                fontsize=9, color=MUTED)
        ax.set(xlim=(-13, 13), ylim=(-2.5, 20), aspect="equal")
        ax.set_xlabel("Yards sideways")
    axes[3].text(3, 17, "Continues to\nabout 55 yd", fontsize=9, color=MUTED)
    axes[0].set_ylabel("Yards upfield")
    frame(fig, "The four routes in this study",
          f"Combine runs by the {rows.nfl_id.nunique()} training receivers (gray), with "
          f"{EXAMPLE} highlighted (blue). Each run begins at the black dot.",
          SOURCE + "Lines stop half a second after the break. Left and right depend on which side of "
          f"the field the drill is run.\n{missing} curl recordings with no detected break are left "
          "out.", top=0.71, bottom=0.17, left=0.06, right=0.98, wspace=0.08)
    return fig


def route_phases():
    row = first_attempt(EXAMPLE, "OUT")
    side, up = combine_path(row)
    segments = segment_route(row.dir, row.s, row.x, row.route_ran)
    seconds = np.arange(len(row.s)) * FRAME_SECONDS
    heading = np.unwrap(row.dir, period=360)
    turned = np.abs(heading - np.median(heading[segments[0]]))
    fig = plt.figure(figsize=(12, 6.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.35])
    path, speed, turn = (fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]),
                         fig.add_subplot(grid[1, 1]))
    meaning = {"Stem": "runs straight upfield", "Break": "makes the cut",
               "Exit": "leaves the cut"}
    for (name, color), points in zip(PHASES.items(), segments):
        path.scatter(side[points], up[points], s=46, color=color, ec="white", lw=0.8, zorder=3)
        middle = points[len(points) // 2]
        offsets = {"Stem": (-14, 0), "Break": (-20, -24), "Exit": (0, -26)}
        path.annotate(f"{name}\n{meaning[name]}", (side[middle], up[middle]),
                      xytext=offsets[name], textcoords="offset points", fontsize=11,
                      weight="bold", va="center",
                      ha="center" if name == "Exit" else "right")
        for ax, values in ((speed, np.asarray(row.s)), (turn, turned)):
            # Repeat the boundary frame so that the colored line has no gaps.
            joined = points if points[0] == 0 else [points[0] - 1, *points]
            ax.plot(seconds[joined], values[joined], color=color, lw=3)
    path.set(aspect="equal", xlabel="Yards sideways", ylabel="Yards upfield")
    path.margins(0.14)
    speed.set(ylabel="Speed (yd/s)", ylim=(0, None))
    turn.set(ylabel="Degrees turned\nfrom the stem", xlabel="Seconds")
    handles = [Line2D([], [], color=c, lw=3, label=n) for n, c in PHASES.items()]
    speed.legend(handles=handles, frameon=False, ncol=3, loc="lower right")
    frame(fig, "One out route, split into stem, break and exit",
          f"{EXAMPLE}'s {row.draft_year} Combine run. Break efficiency (BER) measures the orange "
          "part.\nStem consistency (RSCR) compares the blue part with the same receiver's other "
          "routes.",
          SOURCE + "One dot every 0.1 seconds. The split comes from "
          "segmentation/route_segmentation.py.", top=0.81, bottom=0.14, left=0.06, right=0.98,
          hspace=0.24, wspace=0.16)
    return fig


def stems(name):
    """First Out, Curl and Go stem for one receiver, from first movement."""
    return {route: data.from_onset(first_attempt(name, route)) for route in ROUTE_COLORS}


def disguise():
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    for ax, name, label in ((axes[0], HIGH_RSCR, "High stem consistency"),
                            (axes[1], LOW_RSCR, "Low stem consistency")):
        for route, (seconds, _, speed) in stems(name).items():
            ax.plot(seconds, speed, color=ROUTE_COLORS[route], lw=2.8)
        ax.set_title(f"{label}: {name}", loc="left", fontsize=13, weight="bold")
        ax.set(xlabel="Seconds since the receiver started moving", xlim=(0, 1.8), ylim=(0, 10))
    axes[0].set_ylabel("Speed (yd/s)")
    handles = [Line2D([], [], color=c, lw=3, label=ROUTE_NAMES[r])
               for r, c in ROUTE_COLORS.items()]
    axes[0].legend(handles=handles, frameon=False, loc="upper left")
    frame(fig, "A well-disguised route starts like every other route",
          "Speed before the cut on three different Combine routes. When the lines sit on top of "
          "each other, a\ndefender gets fewer early clues about which route is coming.",
          SOURCE + "First attempt at each route. Lines end at the break or at 1.8 seconds. "
          "Slants are left out because their stems last only a step or two.\nThe drills had no "
          "defender, so this shows similar movement, not a defender being fooled.",
          preliminary=RSCR_PRELIMINARY, top=0.76, bottom=0.2, left=0.06, right=0.98, wspace=0.08)
    return fig


def route_animation():
    """Run one receiver's four Combine routes from the same spot at the same time."""
    fig, ax = plt.subplots(figsize=(7, 7.6))
    runs, artists = [], []
    for route, color in {**ROUTE_COLORS, "SLANT": VIOLET}.items():
        row = first_attempt(EXAMPLE, route)
        start = np.flatnonzero(np.asarray(row.s) >= data.ONSET_SPEED)[0]
        stop = through_break(row).stop
        side, up = (values[start:stop] - values[start] for values in combine_path(row))
        trail, = ax.plot([], [], color=color, lw=3, alpha=0.5)
        dot, = ax.plot([], [], "o", ms=13, color=color, mec="white", mew=1.5, zorder=3)
        label = ax.text(0, 0, ROUTE_NAMES[route], weight="bold", va="center", visible=False,
                        ha="right" if route == "OUT" else "left")
        runs.append((side, up, route))
        artists.append((trail, dot, label))
    ax.set(xlim=(-12, 12), ylim=(-1, 21), aspect="equal", xlabel="Yards sideways",
           ylabel="Yards upfield")
    clock = ax.text(0.98, 0.03, "", transform=ax.transAxes, ha="right", weight="bold")
    frame(fig, "Four routes, one starting point",
          f"{EXAMPLE}'s Combine runs, lined up at first movement.\nThey share a path until "
          "each one breaks.",
          SOURCE + "Half speed. Each dot stops half a second after its break.",
          top=0.84, bottom=0.13, left=0.1, right=0.97)
    # The go route never breaks. Follow it until the other three have finished.
    last = max(len(side) for side, _, route in runs if route != "GO") - 1

    def draw(step):
        now = min(step / 2, last)  # two drawn frames for each tracking frame
        for (side, up, _), (trail, dot, label) in zip(runs, artists):
            ticks = np.arange(len(up))
            here = min(now, ticks[-1])
            x, y = np.interp(here, ticks, side), np.interp(here, ticks, up)
            done = int(here) + 1
            trail.set_data([*side[:done], x], [*up[:done], y])
            dot.set_data([x], [y])
            # The go route leaves the top of the frame, so pin its label there.
            label.set_position((x - 0.9 if label.get_ha() == "right" else min(x, 9) + 0.9,
                                min(y, 20)))
            label.set_visible(now >= last)
        clock.set_text(f"{now * FRAME_SECONDS:.1f} seconds")
        return [clock]

    # Hold the final frame for two seconds before looping.
    return FuncAnimation(fig, draw, frames=last * 2 + 1 + 20, interval=100)


def combine_to_nfl():
    nfl_id = receiver(EXAMPLE).nfl_id.iloc[0]
    paths = data.nfl_paths(nfl_id)
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.1), sharex=True, sharey=True)
    for ax, route in zip(axes, BER_ROUTES):
        for side, up in paths[route]:
            ax.plot(side, up, color=CONTEXT, lw=1, alpha=0.7)
        row = first_attempt(EXAMPLE, route)
        side, up = combine_path(row)
        keep = through_break(row)
        ax.plot(data.toward_break(side[keep]), up[keep], color=BLUE, lw=3)
        ax.plot(0, 0, "o", ms=9, color=INK, mec="white", mew=1.5, zorder=5)
        ax.set_title(f"{ROUTE_NAMES[route]}: {len(paths[route])} NFL routes", loc="left",
                     fontsize=13, weight="bold")
        ax.set(xlabel="Yards sideways", xlim=(-8, 20), ylim=(-2, 23), aspect="equal")
    axes[0].set_ylabel("Yards upfield")
    handles = [Line2D([], [], color=BLUE, lw=3, label="Combine run"),
               Line2D([], [], color=CONTEXT, lw=2, label="NFL routes, snap to throw")]
    axes[0].legend(handles=handles, frameon=False, loc="upper left", fontsize=10)
    frame(fig, "Combine routes are tidy. NFL routes are not.",
          f"{EXAMPLE}'s Combine run next to the same routes in the 2023 regular season. This is "
          "the gap a\nCombine rating has to cross to say anything about NFL play.",
          SOURCE + "Paths are mirrored so that each one finishes to the right. The Combine line stops "
          "half a second after the break.\nNFL lines stop at the throw, and a few begin with the "
          "receiver already in motion.", top=0.77, bottom=0.16, left=0.06, right=0.98, wspace=0.08)
    return fig


def separation_heatmap():
    plays = load_separation("train")
    cells = plays.groupby(["team_coverage_type", "route_ran"]).separation_at_pass_forward.agg(
        ["mean", "size"])
    order = [c for c in COVERAGE_TYPES if c.endswith("MAN")]
    order += [c for c in COVERAGE_TYPES if c.endswith("ZONE")] + ["PREVENT"]
    means = cells["mean"].unstack().reindex(order)[BER_ROUTES]
    counts = cells["size"].unstack().reindex(order)[BER_ROUTES]
    small = counts < 30
    fig, ax = plt.subplots(figsize=(10, 7.4))
    shown = means.mask(small)
    image = ax.imshow(shown, cmap=SEQUENTIAL, aspect="auto", vmin=1.5, vmax=4.5)
    for i, coverage in enumerate(order):
        for j, route in enumerate(BER_ROUTES):
            value, n = means.loc[coverage, route], counts.loc[coverage, route]
            if small.loc[coverage, route]:
                ax.text(j, i, f"too few plays ({n:.0f})", ha="center", va="center",
                        fontsize=10, color=MUTED)
                continue
            color = "white" if value > 3.05 else INK
            ax.text(j, i - 0.1, f"{value:.1f} yd", ha="center", va="center", fontsize=14,
                    weight="bold", color=color)
            ax.text(j, i + 0.24, f"{n:,.0f} plays", ha="center", va="center", fontsize=9,
                    color=color)
    ax.set_xticks(range(3), [ROUTE_NAMES[r] for r in BER_ROUTES], fontsize=12, color=INK)
    ax.set_yticks(range(len(order)), [c.replace("_", " ").capitalize() for c in order],
                  fontsize=11, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(0.5, 2), minor=True)
    ax.set_yticks(np.arange(0.5, len(order) - 1), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    bar = fig.colorbar(image, ax=ax, pad=0.02, aspect=30)
    bar.set_label("Average separation (yd)")
    bar.outline.set_visible(False)
    frame(fig, "Receivers get more room against zone than man",
          "Average separation, the gap between receiver and defender, when the ball is thrown. In "
          "man coverage a\ndefender follows one receiver. In zone each defender guards an area.",
          SOURCE + f"{len(plays):,} plays by {plays.nfl_id.nunique()} training receivers. Cells "
          "under 30 plays are left blank.", top=0.79, bottom=0.07, left=0.16, right=1.0)
    return fig


def bootstrap_r(x, y):
    """Resample receivers to get a 95% interval for a correlation."""
    draws = np.random.default_rng(SEED).integers(0, len(x), (BOOTSTRAPS, len(x)))
    values = [np.corrcoef(x[d], y[d])[0, 1] for d in draws]
    return np.corrcoef(x, y)[0, 1], *np.percentile(values, [2.5, 97.5])


def ber_vs_separation(table):
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    limit = 2.2
    hidden = 0
    for ax, route in zip(axes, BER_ROUTES):
        group = table[table.route_ran.eq(route)]
        x, y = group.BER.to_numpy(), group.avg_adjusted_separation.to_numpy()
        hidden += (np.abs(y) > limit).sum()
        ax.axhline(0, color="#999999", lw=1)
        ax.scatter(x, y, s=18 + 1.4 * group.n_plays, color=BLUE, alpha=0.6, ec="white", lw=0.8)
        slope, intercept = np.polyfit(x, y, 1)
        ends = np.array([x.min(), x.max()])
        ax.plot(ends, intercept + slope * ends, color=INK, lw=2)
        r, low, high = bootstrap_r(x, y)
        ax.set_title(ROUTE_NAMES[route], loc="left", fontsize=13, weight="bold", pad=24)
        ax.text(0, 1.02, f"r = {r:.2f}  (95% interval {low:.2f} to {high:.2f}), "
                f"{len(group)} receivers", transform=ax.transAxes, fontsize=9.5, color=MUTED)
        ax.set(xlabel="Break efficiency (BER)", ylim=(-limit, limit))
    axes[0].set_ylabel("Yards of separation above expected")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, alpha=0.6, mec="white",
                      ms=np.sqrt(18 + 1.4 * n), label=f"{n} plays") for n in (10, 75, 200)]
    axes[2].legend(handles=handles, frameon=False, loc="lower right", fontsize=9)
    clipped = f" Points outside the vertical range: {hidden}." if hidden else ""
    frame(fig, "Break efficiency is only weakly linked to NFL separation",
          "Each dot is one training receiver. Higher means more open than the play situation "
          "predicts.\nA BER of 100 is average.",
          SOURCE + "BER comes from cross-validation models that did not see the receiver. The "
          f"line and r weight receivers equally.{clipped}\nIntervals resample receivers. BER's inputs were "
          "chosen using these same receivers, so treat the links as exploratory.",
          top=0.74, bottom=0.19, left=0.06, right=0.98, wspace=0.08)
    return fig


def ber_vs_rscr(table):
    table = table.dropna(subset=["BER", "RSCR"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2), sharex=True, sharey=True)
    named = [LOW_RSCR, HIGH_RSCR]
    for ax, route in zip(axes, BER_ROUTES):
        group = table[table.route_ran.eq(route)]
        ax.axhline(0, color="#999999", lw=1)
        ax.axvline(100, color="#999999", lw=1)
        special = group.display_name.isin(named)
        ax.scatter(group.BER[~special], group.RSCR[~special], s=46, color=BLUE, alpha=0.55,
                   ec="white", lw=0.8)
        ax.scatter(group.BER[special], group.RSCR[special], s=80, color=ORANGE, ec="white", lw=1)
        for row in group[special].itertuples():
            above = row.display_name == HIGH_RSCR
            ax.annotate(row.display_name, (row.BER, row.RSCR), xytext=(0, 13 if above else -13),
                        textcoords="offset points", ha="center", va="center", fontsize=9.5, weight="bold",
                        bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 1})
        r, low, high = bootstrap_r(group.BER.to_numpy(), group.RSCR.to_numpy())
        ax.set_title(ROUTE_NAMES[route], loc="left", fontsize=13, weight="bold", pad=24)
        ax.text(0, 1.02, f"r = {r:.2f}  (95% interval {low:.2f} to {high:.2f}), "
                f"{len(group)} receivers", transform=ax.transAxes, fontsize=9.5, color=MUTED)
        ax.set_xlabel("Break efficiency (BER)")
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low - 0.25, high + 0.25)
    axes[0].set_ylabel("Stem consistency (RSCR)")
    axes[0].text(0.98, 0.98, "better on both", transform=axes[0].transAxes, ha="right",
                 va="top", fontsize=9, color=MUTED, style="italic")
    frame(fig, "Break efficiency and stem consistency, side by side",
          "Each dot is one training receiver. The gray lines mark the average, so the upper right "
          "holds receivers\nrated above average on both skills.",
          SOURCE + "Higher RSCR means the start of the route looks more like the receiver's other "
          "routes. BER is out of sample. Intervals resample receivers.",
          preliminary=RSCR_PRELIMINARY, top=0.74, bottom=0.16, left=0.06, right=0.98, wspace=0.08)
    return fig


def expected_calibration():
    plays = load_separation("train")
    plays["bin"] = pd.qcut(plays.expected_separation, 10, labels=False)
    ids = plays.nfl_id.unique()
    grouped = plays.groupby(["nfl_id", "bin"]).separation_at_pass_forward.agg(["sum", "size"])
    total = grouped["sum"].unstack(fill_value=0).loc[ids].to_numpy()
    count = grouped["size"].unstack(fill_value=0).loc[ids].to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(ids), (BOOTSTRAPS, len(ids)))
    low, high = np.percentile(total[draws].sum(1) / count[draws].sum(1), [2.5, 97.5], axis=0)
    miss = plays.adjusted_separation.abs().mean()
    bins = plays.groupby("bin")
    x, y = bins.expected_separation.mean(), bins.separation_at_pass_forward.mean()
    fig, ax = plt.subplots(figsize=(8.5, 7.4))
    ends = [0.5, max(x.max(), high.max()) + 0.5]
    ax.plot(ends, ends, color="#999999", lw=1.5, ls=(0, (4, 3)))
    ax.text(ends[1] - 1.1, ends[1] - 0.75, "perfect prediction", rotation=45, ha="center",
            va="center", color=MUTED, fontsize=10, rotation_mode="anchor")
    ax.vlines(x, low, high, color=BLUE, lw=2.5, alpha=0.45)
    ax.scatter(x, y, s=60, color=BLUE, zorder=3)
    ax.set(xlim=ends, ylim=ends, aspect="equal", xlabel="Expected separation (yd)",
           ylabel="Actual separation at the throw (yd)")
    frame(fig, "Expected separation matches reality on average",
          "The model predicts separation from the play situation alone. Each dot averages a tenth "
          "of\nthe plays, from least to most predicted separation.",
          SOURCE + f"{len(plays):,} training plays, each predicted by a model that did not see "
          "that receiver.\nBars are 95% intervals from resampling receivers. Predictions for "
          f"single plays miss by {miss:.1f} yards on average.", top=0.83, bottom=0.15, left=0.1, right=0.97)
    return fig


def cohort():
    steps = data.cohort()
    sizes = {size for _, _, size in steps}
    people = (f"All {sizes.pop()} receivers remain after every filter." if len(sizes) == 1 else
              f"The filters take the group from {steps[0][2]} receivers to {steps[-1][2]}.")
    fig, ax = plt.subplots(figsize=(11, 5.8))
    values = [n for _, n, _ in steps]
    ax.barh(range(len(steps)), values, height=0.55, color=BLUE)
    for i, (_, n, _) in enumerate(steps):
        dropped = "" if i == 0 else f"   (−{values[i - 1] - n:,})"
        ax.text(n + 120, i, f"{n:,} plays{dropped}", va="center", weight="bold")
    ax.set_yticks(range(len(steps)), [label for label, _, _ in steps], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.38)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[["bottom", "left"]].set_visible(False)
    frame(fig, f"How {values[0]:,} NFL plays became {values[-1]:,}",
          f"One play here means one receiver running one route. Each row applies one more filter.\n{people}",
          SOURCE + "Regular seasons only. Counts cover all receivers, including the held-out "
          "test group. No outcomes are shown.", top=0.8, bottom=0.08, left=0.27, right=0.99)
    return fig


FIGURES = {
    "01_route_guide": route_guide,
    "02_route_phases": route_phases,
    "03_combine_to_nfl": combine_to_nfl,
    "04_cohort": cohort,
    "05_separation_by_coverage": separation_heatmap,
    "06_expected_separation_calibration": expected_calibration,
    "07_ber_vs_separation": ber_vs_separation,
    "08_disguise_speed_rscr": disguise,
    "09_ber_vs_rscr": ber_vs_rscr,
    "10_route_animation": route_animation,
}
NEEDS_TABLE = {"07_ber_vs_separation", "09_ber_vs_rscr"}
