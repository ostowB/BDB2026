"""Regenerate every figure, or only those whose names contain the given words."""
import argparse
from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter

from visualizations.charts import FIGURES, NEEDS_TABLE
from visualizations.data import route_table
from visualizations.style import plt

OUTPUT = Path(__file__).resolve().parent / "figures"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="for example: rscr, or 01 05")
    words = parser.parse_args().names
    chosen = [n for n in FIGURES if not words or any(w in n for w in words)]
    if not chosen:
        parser.error("No figure matches. Choose from " + ", ".join(FIGURES))
    OUTPUT.mkdir(exist_ok=True)
    table = route_table() if NEEDS_TABLE.intersection(chosen) else None
    for name in chosen:
        result = FIGURES[name](table) if name in NEEDS_TABLE else FIGURES[name]()
        if isinstance(result, FuncAnimation):
            path = OUTPUT / f"{name}.gif"
            result.save(path, writer=PillowWriter(fps=10), dpi=90)
        else:
            path = OUTPUT / f"{name}.png"
            result.savefig(path, dpi=180)
        plt.close("all")
        print(path, flush=True)


if __name__ == "__main__":
    main()
