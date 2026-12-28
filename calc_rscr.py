from itertools import combinations
from math import hypot
from statistics import mean, stdev
from data_prep import df_stems, player_ids, RSCR_ROUTES, train_ids
from data_prep import df_final
from segmentation.route_segmentation import segment_route

route_pairs = list(combinations(sorted(set(RSCR_ROUTES.values())), 2))
average_distances = {}

#Loop through all players
for id in player_ids:
    df_individual = df_stems.loc[df_stems["nfl_id"] == id]
    stems = []

    #Build stems for each route for each player
    for _,route in df_individual.iterrows():
        seg_indices = segment_route(route["dir"],route["s"],route["x"],route["route_ran"])
        stem = {
            "route_ran": route["route_ran"],
            "x": [],
            "y": []
        }
        for i in seg_indices[0]:
            stem["x"].append(route["x"][i] - route["x"][0])
            stem["y"].append(route["y"][i] - route["y"][0])
        stems.append(stem)

    # Average repeated attempts before comparing routes.
    mean_stems = {}
    for name in df_individual["route_ran"].unique():
        attempts = [s for s in stems if s["route_ran"] == name]
        length = min(len(s["x"]) for s in attempts)
        mean_stems[name] = {"x": [], "y": []}
        for i in range(length):
            mean_stems[name]["x"].append(mean(s["x"][i] for s in attempts))
            mean_stems[name]["y"].append(mean(s["y"][i] for s in attempts))

    #Find all combos of routes and calculate average point distance
    average_distances[id] = {}
    for pair in route_pairs:
        first, second = pair
        if first not in mean_stems or second not in mean_stems:
            average_distances[id][pair] = None
            continue
        a, b = mean_stems[first], mean_stems[second]
        length = min(len(a["x"]), len(b["x"]))
        point_distances = []
        for i in range(length):
            dx = a["x"][i] - b["x"][i]
            dy = a["y"][i] - b["y"][i]
            point_distances.append(hypot(dx, dy))
        average_distances[id][pair] = mean(point_distances)

#Calc average and sd for each route combo with training data
train_distances = [average_distances[id] for id in train_ids]
means = {}
stds = {}
for pair in route_pairs:
    values = []
    for player_distances in train_distances:
        distance = player_distances[pair]
        if distance is not None:
            values.append(distance)

    means[pair] = mean(values)
    stds[pair] = stdev(values)

#Standardize all average distances
for id in player_ids:
    for pair in route_pairs:
        if average_distances[id][pair] is not None:
            average_distances[id][pair] = -((average_distances[id][pair]-means[pair])/stds[pair])

#Sum scores for each player to create final metric
rcsr = {}
dist_list = []
pair_counts = {}
for id in player_ids:
    dist_list.clear()
    for pair in route_pairs:
        if average_distances[id][pair] is not None:
            dist_list.append(average_distances[id][pair])
    pair_counts[id] = len(dist_list)
    rcsr[id] = mean(dist_list)
print(rcsr)

# Add each player's score to every matching row.
df_final["RSCR"] = df_final["nfl_id"].map(rcsr)
df_final["rscr_pairs"] = df_final["nfl_id"].map(pair_counts)

# Show each receiver once, highest score first.
standings = df_final[["nfl_id", "display_name", "RSCR", "rscr_pairs"]]
standings = standings.drop_duplicates("nfl_id")
standings = standings.sort_values("RSCR", ascending=False)
standings.index = range(1, len(standings) + 1)
standings.index.name = "Rank"
print(standings.to_string())