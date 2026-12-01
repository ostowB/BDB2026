import pandas as pd 
from break_detection import calculate_break_point, df_wr,window_size,baseline
df_wr["break_duration"] = 0.0
#One issue is that if any cuts are only 1 frame long then angular velo = 0 
#I just calculate all angular velo using one frame before and one frame after the cut 
df_wr["angular_velo"] = 0.0
df_wr["speed_retention_%"] = 0.0

#loops through df_wr to calculate inputs for BER
for index, row in df_wr.iterrows(): 
    break_points = calculate_break_point(row["dir"],window_size,baseline)
    df_wr.loc[index,"break_duration"] = len(break_points) * 0.1
    angular_diff = (row["dir"][break_points[-1]+1] - row["dir"][break_points[0]-1] + 180) % 360 - 180
    df_wr.loc[index,"angular_velo"] = angular_diff/((len(break_points)) * 0.1)
    exit_speed = row["s"][break_points[-1]+1]
    enter_speed = 0
    i = 0
    while i<break_points[0]: 
        if row["s"][i] > enter_speed:
            enter_speed = row["s"][i]
        i+=1
    df_wr.loc[index, "speed_retention_%"] = ((exit_speed-enter_speed)/enter_speed)*100
#combines rows by each player and their route type
player_combine = df_wr.groupby(["nfl_id", "drill_name"]).agg(
    break_duration=("break_duration", "mean"),
    angular_velo=("angular_velo", "mean"),
    speed_retention=("speed_retention_%", "mean"),
    route_attempts=("attempt", "count")
).reset_index()

#game data
df_game = pd.read_csv("nfl-big-data-bowl-2027/player_play.csv")
df_game = df_game.groupby(["nfl_id","route_ran"]).agg(
    avg_seperation = ("separation_at_pass_forward","mean")
).reset_index()

#name data 
df_names = pd.read_csv("nfl-big-data-bowl-2027/players.csv")
df_names = df_names.loc[df_names["nfl_position"]=="WR"]
df_names = df_names[["nfl_id","display_name"]]

#routes have different names in two datasets so change to match 
route_mapping = {
    "SLANT_ROUTE_LEFT": "SLANT",
    "SPEED_OUT_ROUTE_LEFT": "OUT",
    "CURL_ROUTE_RIGHT": "HITCH",
    "SLOT_SAIL_ROUTE_RIGHT": "CORNER"
}
#old route name is now stored in original route col
player_combine["original_route"] = player_combine["drill_name"]
player_combine["drill_name"] = player_combine["drill_name"].replace(route_mapping)

df_merged = df_game.merge(
    player_combine,
    left_on=["nfl_id", "route_ran"],
    right_on=["nfl_id", "drill_name"],
    how="inner"
)
#merge all data into 1 df 
df_final = df_names.merge(
    df_merged, 
    on=["nfl_id"],
    how="inner"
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