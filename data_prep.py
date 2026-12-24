import pandas as pd 
from break_detection import BER_ROUTES, FRAME_SECONDS, calculate_break_point, df_wr

df_wr["break_duration"] = float("nan")
df_wr["angular_velo"] = float("nan")
df_wr["speed_retention_%"] = float("nan")

for index, row in df_wr.iterrows():
    _, break_points, _ = calculate_break_point(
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
    enter_speed = max(row["s"][:break_points[0]])
    if enter_speed > 0:
        df_wr.loc[index, "speed_retention_%"] = ((exit_speed - enter_speed) / enter_speed) * 100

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
plays = pd.read_csv("nfl-big-data-bowl-2027/player_play.csv", usecols=keys + ["game_id", "play_id", target])
plays = plays.loc[plays["route_ran"].isin(BER_ROUTES.values())].dropna(subset=[target, "team_coverage_type"])
plays = plays.merge(games.loc[games["season_type"].eq("REG")], on="game_id", validate="many_to_one")
unknown = set(plays["team_coverage_type"]) - set(COVERAGE_TYPES)
if unknown:
    raise ValueError(f"Review unexpected coverage labels: {unknown}")
plays["team_coverage_type"] = pd.Categorical(plays["team_coverage_type"], categories=COVERAGE_TYPES)

players = pd.read_csv("nfl-big-data-bowl-2027/players.csv")
df_names = players.loc[players["nfl_position"].eq("WR"), ["nfl_id", "display_name"]]
# Keep individual plays for modeling and observed cells for the visualization.
df_plays = plays.merge(df_names, on="nfl_id", validate="many_to_one").merge(
    player_combine, on=["nfl_id", "route_ran"], validate="many_to_one"
)
df_game = df_plays.groupby(keys, observed=True, as_index=False).agg(
    avg_separation=(target, "mean"),
    route_count=(target, "size"),
)
df_final = df_game.merge(player_combine, on=["nfl_id", "route_ran"], validate="many_to_one").merge(
    df_names, on="nfl_id", validate="many_to_one"
)

from sklearn.model_selection import train_test_split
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
df_train = df_final[df_final["nfl_id"].isin(train_ids)]
df_val = df_final[df_final["nfl_id"].isin(val_ids)]
df_test = df_final[df_final["nfl_id"].isin(test_ids)]

if __name__ == "__main__":
    print(pd.crosstab(df_plays["team_coverage_type"], df_plays["route_ran"]))
