import pandas as pd
from sklearn.model_selection import train_test_split
import separation_outputs as separation
from segmentation.route_segmentation import FRAME_SECONDS, segment_route

# GO supplies a stem for RSCR only. Both speed-out labels map to NFL OUT.
BER_ROUTES = {
    "SLANT_ROUTE_LEFT": "SLANT",
    "SPEED_OUT_LEFT": "OUT",
    "SPEED_OUT_ROUTE_LEFT": "OUT",
    "CURL_ROUTE_RIGHT": "HITCH",
}
RSCR_ROUTES = {**BER_ROUTES, "GO_ROUTE_RIGHT": "GO"}

def load_combine_attempts():
    """Return all stem attempts and the subset with directional breaks."""
    tracking = pd.read_csv("nfl-big-data-bowl-2027/combine_tracking.csv")
    frames = tracking.loc[
        tracking["drill_type"].eq("SKILL_DRILLS_WR")
        & tracking["entity_type"].eq("PLAYER")
        & tracking["drill_name"].isin(RSCR_ROUTES)
    ].sort_values("time")
    attempt_keys = ["event_id", "nfl_id", "draft_year", "drill_type", "drill_name", "attempt", "entity_type"]
    df_stems = frames.groupby(attempt_keys, as_index=False).agg(
        {field: list for field in ["time", "x", "y", "s", "a", "dis", "dir"]}
    )
    df_stems["route_ran"] = df_stems["drill_name"].map(RSCR_ROUTES)
    df_wr = df_stems.loc[df_stems["drill_name"].isin(BER_ROUTES)].copy().reset_index(drop=True)
    return df_stems, df_wr


df_stems, df_wr = load_combine_attempts()
df_wr["break_duration"] = float("nan")
df_wr["angular_velo"] = float("nan")
df_wr["speed_retention_%"] = float("nan")

for index, row in df_wr.iterrows():
    _, break_points, _ = segment_route(
        row["dir"], row["s"], row["x"], row["route_ran"]
    )
    if not break_points:
        continue

    duration = len(break_points) * FRAME_SECONDS
    # Each returned index ends one interval, including one-frame turns.
    angles = row["dir"]
    total_turn = sum((angles[i] - angles[i - 1] + 180) % 360 - 180 for i in break_points)
    df_wr.loc[index, "break_duration"] = duration
    df_wr.loc[index, "angular_velo"] = total_turn / duration

    exit_speed = row["s"][break_points[-1] + 1]
    entry_speed = max(row["s"][:break_points[0]])
    if entry_speed > 0:
        df_wr.loc[index, "speed_retention_%"] = ((exit_speed - entry_speed) / entry_speed) * 100

# Pool repetitions within each WR and mapped route, including both OUT labels.
player_combine = df_wr.groupby(["nfl_id", "route_ran"], as_index=False).agg(
    break_duration=("break_duration", "mean"),
    angular_velo=("angular_velo", "mean"),
    speed_retention=("speed_retention_%", "mean"),
    route_attempts=("attempt", "count"),
)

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
df_final = df_game.merge(player_combine, on=["nfl_id", "route_ran"], validate="many_to_one").merge(
    df_names, on="nfl_id", validate="many_to_one"
)

player_ids = df_final["nfl_id"].unique()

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

# Average predictions and residuals in yards over scored plays only.
# The model imports this module before its prediction files exist.
scored = []
for split, ids in (("train", train_ids), ("validation", val_ids), ("test", test_ids)):
    if (separation.OUTPUT / separation.FILES[split]).exists():
        predictions = separation.load_separation(split, plays=df_plays)
        if not predictions["nfl_id"].isin(ids).all():
            raise ValueError(f"Receiver split mismatch in {split} predictions")
        scored.append(predictions)

if scored:
    separation_means = pd.concat(scored, ignore_index=True).groupby(keys, as_index=False).agg(
        expected_separation=(separation.EXPECTED, "mean"),
        adjusted_separation=(separation.ADJUSTED, "mean"),
        scored_count=(separation.EXPECTED, "size"),
    )
    df_final = df_final.merge(separation_means, on=keys, how="left", validate="one_to_one")
    df_final["scored_count"] = df_final["scored_count"].fillna(0).astype(int)
else:
    df_final["expected_separation"] = float("nan")
    df_final["adjusted_separation"] = float("nan")
    df_final["scored_count"] = 0

df_train = df_final[df_final["nfl_id"].isin(train_ids)]
df_val = df_final[df_final["nfl_id"].isin(val_ids)]
df_test = df_final[df_final["nfl_id"].isin(test_ids)]

if __name__ == "__main__":
    #print(pd.crosstab(df_plays["team_coverage_type"], df_plays["route_ran"]))
    print(df_final.loc[0])