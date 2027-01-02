"""Inputs for the figures. Every receiver shown belongs to the training split."""
import numpy as np
import pandas as pd

from data_prep import BER_ROUTES, df_names, df_plays, df_stems, train_ids
from segmentation.route_segmentation import FRAME_SECONDS, segment_route

ONSET_SPEED = 1.0  # yd/s, the movement threshold RSCR uses
NFL = "nfl-big-data-bowl-2027/"


def attempts():
    """Combine attempts by training receivers, including Go."""
    return df_stems[df_stems.nfl_id.isin(train_ids)]


def from_onset(row):
    """Seconds, yards upfield and speed for one stem, zeroed at first movement."""
    stem = segment_route(row.dir, row.s, row.x, row.route_ran)[0]
    speed = np.asarray(row.s)[stem]
    moving = np.flatnonzero(speed >= ONSET_SPEED)
    if not len(moving):
        return None
    start = moving[0]
    depth = np.asarray(row.x)[stem][start:]
    return np.arange(len(depth)) * FRAME_SECONDS, depth - depth[0], speed[start:]


def toward_break(lateral):
    """Flip a sideways path when needed so that it finishes on the positive side."""
    lateral = np.asarray(lateral, dtype=float) - lateral[0]
    return -lateral if lateral[-1] < 0 else lateral


def route_table():
    """Training receiver-routes: held-out BER, RSCR and mean adjusted separation."""
    from data_prep import build_df_final
    from rscr.calc_rscr import ratings

    table = build_df_final(ratings.reset_index())
    return table[table.split.eq("train")].copy()


def nfl_paths(nfl_id):
    """One receiver's 2023 paths from the snap to the throw, upfield and toward the break."""
    plays = df_plays[df_plays.nfl_id.eq(nfl_id) & df_plays.season.eq(2023)]
    chunks = pd.read_csv(NFL + "game_tracking_2023.csv", chunksize=1_000_000,
                         usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "event"])
    track = pd.concat([c[c.nfl_id.eq(nfl_id)] for c in chunks])
    track = track.merge(plays[["game_id", "play_id", "route_ran"]], on=["game_id", "play_id"],
                        validate="many_to_one")
    sides = pd.read_csv(NFL + "player_play.csv",
                        usecols=["game_id", "play_id", "nfl_id", "play_direction"])
    sides = sides[sides.nfl_id.eq(nfl_id)].set_index(["game_id", "play_id"]).play_direction
    paths = {route: [] for route in BER_ROUTES.values()}
    for key, play in track.sort_values("time").groupby(["game_id", "play_id"]):
        snap = np.flatnonzero(play.event.eq("ball_snap"))
        throw = np.flatnonzero(play.event.eq("pass_forward"))
        if not len(snap) or not len(throw) or throw[0] <= snap[0]:
            continue
        play = play.iloc[snap[0]:throw[0] + 1]
        upfield = (play.x - play.x.iloc[0]).to_numpy()
        if sides[key] == "left":
            upfield = -upfield
        paths[play.route_ran.iloc[0]].append((toward_break(play.y.to_numpy()), upfield))
    return paths


def cohort():
    """Count receiver-plays after each filter. Uses no separation values."""
    games = pd.read_csv(NFL + "games.csv", usecols=["game_id", "season_type"])
    regular = games.loc[games.season_type.eq("REG"), "game_id"]
    target = "separation_at_pass_forward"
    plays = pd.read_csv(NFL + "player_play.csv", usecols=[
        "game_id", "nfl_id", "route_ran", "team_coverage_type", target])
    prospects = set(df_names.nfl_id) & set(pd.read_csv(
        NFL + "combine_tracking.csv", usecols=["nfl_id"]).nfl_id)
    plays = plays[plays.game_id.isin(regular) & plays.route_ran.isin(BER_ROUTES.values())
                  & plays.nfl_id.isin(prospects)]
    measured = plays.dropna(subset=[target])
    covered = measured.dropna(subset=["team_coverage_type"])
    from data_prep import build_analysis_plays
    from separation_outputs import load_separation

    scored = pd.concat([load_separation(s)[["nfl_id"]] for s in ("train", "validation", "test")])
    steps = [
        ("Slant, out and hitch routes by\nreceivers tracked at the Combine", plays),
        ("Separation at the throw recorded", measured),
        ("Coverage recorded", covered),
        ("Ran the same route at the Combine", df_plays),
        ("No play shared between\ntraining and held-out receivers", scored),
        ("Break rating passes quality checks", build_analysis_plays()),
    ]
    return [(label, len(rows), rows.nfl_id.nunique()) for label, rows in steps]
