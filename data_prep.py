import pandas as pd
from sklearn.model_selection import train_test_split
from separation.ber.features import BER_ROUTES, RSCR_ROUTES, add_components, load_combine_attempts
from separation.ber.score import aggregate

df_stems, df_wr = load_combine_attempts()
# Hitch: turn, entry, bend2, drop, gain. Out: angular_speed, shorter_duration,
# speed_retention. Slant: acceleration, bend2. Keep the original signed columns.
df_wr = add_components(df_wr)
player_combine = aggregate(df_wr)

COVERAGE_TYPES = (
    "COVER_0_MAN", "COVER_1_MAN", "COVER_2_MAN", "COVER_2_ZONE",
    "COVER_3_ZONE", "COVER_4_ZONE", "COVER_6_ZONE", "PREVENT",
)
keys = ["nfl_id", "route_ran", "team_coverage_type"]
target = "separation_at_pass_forward"
games = pd.read_csv("nfl-big-data-bowl-2027/games.csv", usecols=["game_id", "season_type", "season"])
play_columns = keys + [
    "game_id", "play_id", "cushion", "receiver_alignment", "in_motion_at_ball_snap",
    "down", "yards_to_go", "offense_formation", "possession_team", "yardline_side",
    "yardline_number", target,
]
plays = pd.read_csv("nfl-big-data-bowl-2027/player_play.csv", usecols=play_columns)
plays = plays.loc[plays["route_ran"].isin(BER_ROUTES.values())].dropna(subset=[target, "team_coverage_type"])
plays = plays.merge(games.loc[games["season_type"].eq("REG")], on="game_id")

players = pd.read_csv("nfl-big-data-bowl-2027/players.csv")
df_names = players.loc[players["nfl_position"].eq("WR"), ["nfl_id", "display_name"]]

# Keep individual plays for modeling and observed cells for the visualization.
df_stems = df_stems.merge(df_names, on = "nfl_id")
df_plays = plays.merge(df_names, on="nfl_id", validate="many_to_one").merge(
    player_combine, on=["nfl_id", "route_ran"], validate="many_to_one"
)
df_game = df_plays.groupby(keys, as_index=False).agg(
    avg_separation=(target, "mean"),
    route_count=(target, "size"),
)
df_summary = df_game.merge(player_combine, on=["nfl_id", "route_ran"], validate="many_to_one").merge(
    df_names, on="nfl_id", validate="many_to_one"
)

player_ids = df_summary["nfl_id"].unique()

# Split players: 70% training, 30% remaining
train_ids, remaining_ids = train_test_split(
    player_ids,
    test_size=0.30,
    random_state=42
)
# Split remaining players: 15% validation, 15% testing
val_ids, test_ids = train_test_split(
    remaining_ids,
    test_size=0.50,
    random_state=42
)
SPLITS = {"train": train_ids, "validation": val_ids, "test": test_ids}


def build_analysis_plays(rscr=None):
    """Reconstruct matched receiver-plays for hierarchical and coverage models."""
    from separation.ber.analysis import build_play_table

    return build_play_table(df_plays, df_wr, player_combine, SPLITS, rscr)


def build_df_final(rscr=None):
    """Return one row per eligible receiver and route across regular seasons."""
    from separation.ber.analysis import build_final

    return build_final(df_plays, df_wr, player_combine, SPLITS, rscr)


def __getattr__(name):
    # Upstream fitting imports data_prep before any prediction files exist.
    labels = {"df_train": "train", "df_val": "validation", "df_test": "test"}
    if name == "df_final" or name in labels:
        if "df_final" not in globals():
            globals()["df_final"] = build_df_final()
        frame = globals()["df_final"]
        if name == "df_final":
            return frame
        return frame.loc[frame.split.eq(labels[name])].copy()
    raise AttributeError(name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--export-final", action="store_true")
    parser.add_argument("--rscr", help="CSV with nfl_id, RSCR and optional route_ran")
    args = parser.parse_args()
    if args.export_final:
        frame = build_df_final(pd.read_csv(args.rscr) if args.rscr else None)
        frame.to_csv("outputs/ber/df_final.csv", index=False)
        print(frame.groupby("split").agg(
            plays=("n_plays", "sum"), ratings=("route_ran", "size"),
            receivers=("nfl_id", "nunique")))
    else:
        print(pd.crosstab(df_plays["team_coverage_type"], df_plays["route_ran"]))
