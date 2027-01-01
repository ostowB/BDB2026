"""Browse training receivers' Combine attempts, one panel per route attempt."""
import os
import sys
from itertools import zip_longest
from math import ceil
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # IDE Run File starts in the script directory. data_prep reads root-relative CSVs.
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    os.chdir(project_root)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Button
import numpy as np

from data_prep import df_names, df_wr, train_ids
from segmentation.route_segmentation import segment_route

ROWS, COLUMNS = 4, 3
PHASES = [("Stem", "#2166cb"), ("Break", "#df4917"), ("Exit", "#008262")]
ROUTES = {"SLANT": "Slant", "OUT": "Out", "HITCH": "Curl / Hitch"}


def training_attempts():
    """Sort by receiver and attempt while preserving the original row indices."""
    attempts = df_wr[df_wr["nfl_id"].isin(train_ids)].join(
        df_names.set_index("nfl_id")["display_name"], on="nfl_id"
    )
    return attempts.sort_values(["display_name", "nfl_id", "attempt", "event_id"])


def player_rows(attempts):
    """Keep each player's Slant, Out and Curl in fixed columns, including repeats."""
    rows = []
    for _, player in attempts.groupby("nfl_id", sort=False):
        columns = [player.index[player["route_ran"] == route] for route in ROUTES]
        rows.extend(zip_longest(*columns))
    return rows


def plot_attempt(ax, attempt):
    # Rotate 90 degrees counterclockwise so positive field x points up.
    x, y = -np.asarray(attempt["y"]), np.asarray(attempt["x"])
    segments = segment_route(
        attempt["dir"], attempt["s"], attempt["x"], attempt["route_ran"]
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    ax.margins(0.13)
    ax.plot(x, y, color="#abbaca", linewidth=1.2, zorder=0)
    for (label, color), points in zip(PHASES, segments):
        is_break = label == "Break"
        ax.scatter(x[points], y[points], c=color, s=22 if is_break else 12,
                   linewidths=0, zorder=3 if is_break else 2)

    turn = segments[1]
    frames = f"Break {turn[0]}–{turn[-1]}" if turn else "No break"
    ax.set_title(f"{ROUTES[attempt['route_ran']]}  ·  {attempt['display_name']}",
                 fontsize=10, weight="bold", color="#182f48", pad=18)
    ax.text(0.5, 1.02, f"#{attempt.name}   /   {attempt['draft_year']}   /   "
            f"Attempt {attempt['attempt']}   /   {frames}",
            ha="center", transform=ax.transAxes, fontsize=8, color="#50657a")


def browse(attempts):
    fig, axes = plt.subplots(ROWS, COLUMNS, figsize=(12, 9))
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.025, right=0.975,
                        hspace=0.54, wspace=0.1)
    fig.text(0.04, 0.95, "Combine route review", weight="bold", fontsize=18, color="#182f48")
    fig.text(0.04, 0.92, "Training receivers   /   One dot per 0.1 s   /   Each panel scaled independently",
             fontsize=9, color="#50657a")
    handles = [Line2D([], [], color=color, marker="o", linestyle="", label=label)
               for label, color in PHASES]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.97, 0.97), handletextpad=0.2, columnspacing=1)
    status = fig.text(0.5, 0.04, "", ha="center", color="#182f48")
    rows = player_rows(attempts)
    pages = ceil(len(rows) / ROWS)
    page = 0

    def show_page(step):
        nonlocal page
        page = (page + step) % pages
        first = page * ROWS
        batch = rows[first:first + ROWS]
        for ax in axes.flat:
            ax.clear()
            ax.set_axis_off()
        for axis_row, indices in zip(axes, batch):
            for ax, index in zip(axis_row, indices):
                if index is not None:
                    plot_attempt(ax, attempts.loc[index])
        status.set_text(f"Page {page + 1} of {pages}     /     "
                        f"{attempts['nfl_id'].nunique()} receivers   /   {len(attempts)} attempts")
        fig.canvas.draw_idle()

    previous = Button(fig.add_axes([0.05, 0.02, 0.12, 0.05]), "Previous")
    following = Button(fig.add_axes([0.83, 0.02, 0.12, 0.05]), "Next")
    previous.on_clicked(lambda event: show_page(-1))
    following.on_clicked(lambda event: show_page(1))
    show_page(0)
    plt.show()

if __name__ == "__main__":
    browse(training_attempts())