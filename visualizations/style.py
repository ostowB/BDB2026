"""Shared colors and chart furniture."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
# The first three categorical slots stay distinguishable with color blindness.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
VIOLET = "#6a4ce2"  # used only where every route is also labeled
PHASES = {"Stem": BLUE, "Break": ORANGE, "Exit": AQUA}
ROUTE_COLORS = {"OUT": BLUE, "HITCH": ORANGE, "GO": AQUA}
ROUTE_NAMES = {"SLANT": "Slant", "OUT": "Out", "HITCH": "Curl / Hitch", "GO": "Go"}
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list(
    "separation", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#b8b8b8",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "lines.solid_capstyle": "round",
})


def frame(fig, title, subtitle, note, preliminary=False, top=0.8, bottom=0.17, **margins):
    """Add the title, plain-language subtitle and source note in reserved margins."""
    height = fig.get_figheight()
    fig.subplots_adjust(top=top, bottom=bottom, **margins)
    fig.text(0.03, 1 - 0.18 / height, title, fontsize=17, weight="bold", va="top")
    fig.text(0.03, 1 - 0.56 / height, subtitle, fontsize=11, color=MUTED, va="top",
             linespacing=1.35)
    fig.text(0.03, 0.12 / height, note, fontsize=8.5, color=MUTED, va="bottom", linespacing=1.35)
    if preliminary:
        fig.text(0.975, 1 - 0.2 / height, "PRELIMINARY: RSCR before bug fixes", fontsize=9,
                 weight="bold", ha="right", va="top", color="#9a3b00",
                 bbox={"boxstyle": "round,pad=0.35", "fc": "#fff1e8", "ec": "#f47230"})
