import pandas as pd 
import numpy as np
from scipy.stats import circmean
import matplotlib.pyplot as plt
# GO supplies a stem for RSCR only. Both speed-out labels map to NFL OUT.
BER_ROUTES = {
    "SLANT_ROUTE_LEFT": "SLANT",
    "SPEED_OUT_LEFT": "OUT",
    "SPEED_OUT_ROUTE_LEFT": "OUT",
    "CURL_ROUTE_RIGHT": "HITCH",
}
RSCR_ROUTES = {**BER_ROUTES, "GO_ROUTE_RIGHT": "GO"}

df = pd.read_csv("nfl-big-data-bowl-2027/combine_tracking.csv")
frames = df.loc[
    df["drill_type"].eq("SKILL_DRILLS_WR")
    & df["entity_type"].eq("PLAYER")
    & df["drill_name"].isin(RSCR_ROUTES)
].sort_values("time")
attempt_keys = ["event_id", "nfl_id", "draft_year", "drill_type", "drill_name", "attempt", "entity_type"]
df_stems = frames.groupby(attempt_keys, as_index=False).agg(
    {field: list for field in ["time", "x", "y", "s", "a", "dis", "dir"]}
)
df_stems["route_ran"] = df_stems["drill_name"].map(RSCR_ROUTES)
df_wr = df_stems.loc[df_stems["drill_name"].isin(BER_ROUTES)].copy().reset_index(drop=True)

#manipulate these values to test algorithm and find optimal window/baseline!
window_size = 4  #How many frames should I look at? How do I decide upon this? (4 good)
row_num = 101
baseline = 30  #this baseline should be fixed but idk to value (30 good)

def calculate_break_point(angle_list,window_size, baseline): 
    break_indices = []
    angle_list = angle_list.copy()
    max_angular_diff = 0
    max_index = 0 
    #find the index of the frame with the greatest cut
    for i in range(window_size,len(angle_list)-window_size): 
        before = angle_list[i-window_size:i]
        after = angle_list[i+1:i+window_size+1]
        before_avg = circmean(before, high=360, low=0)
        after_avg = circmean(after, high=360, low=0)
        angular_diff = (after_avg - before_avg + 180) % 360 - 180
        if abs(angular_diff)>abs(max_angular_diff): 
            max_angular_diff = angular_diff
            max_index = i 
    break_indices.append(max_index)
    
    #foward loop to get nearby frame indices
    m = max_index
    while m < len(angle_list)-window_size-1:
        m+=1
        before = angle_list[m-window_size:m]
        after = angle_list[m+1:m+window_size+1]
        before_avg = circmean(before, high=360, low=0)
        after_avg = circmean(after, high=360, low=0)
        angular_diff = (after_avg - before_avg + 180) % 360 - 180
        if abs(angular_diff) < abs(baseline):
            break
        break_indices.append(m)
    #backwards loop to get nearby frame indices
    n = max_index
    while n>window_size:
        n-=1
        before = angle_list[n-window_size:n]
        after = angle_list[n+1:n+window_size+1]
        before_avg = circmean(before, high=360, low=0)
        after_avg = circmean(after, high=360, low=0)
        angular_diff = (after_avg - before_avg + 180) % 360 - 180
        if abs(angular_diff) < abs(baseline):
            break
        break_indices.insert(0,n)
    return break_indices

if __name__ == "__main__":
    #testing function/visualization
    points = calculate_break_point(df_wr.iloc[row_num]["dir"],window_size,baseline) 
    print(points)

    #plot route/cut points
    route = df_wr.iloc[row_num]
    plt.figure(figsize=(10, 6))
    plt.plot(route["y"], route["x"], marker=".", markersize=3)
    for i in points:
        plt.scatter(route["y"][i], route["x"][i], color="red")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(route["drill_name"])
    plt.axis("equal")  

    #Calculate avg frames per cut to see if realistic
    route_cut_lengths = {}
    for _, row in df_wr.iterrows():
        angles = row["dir"]
        cut_indices = calculate_break_point(angles, window_size,baseline)
        # Number of frames in the cut
        cut_length = len(cut_indices)
        route = row["drill_name"]
        if route not in route_cut_lengths:
            route_cut_lengths[route] = []
        route_cut_lengths[route].append(cut_length)

    for route, lengths in route_cut_lengths.items():
        print(f"{route}: {np.mean(lengths):.2f} frames")

    #show graph
    plt.show()  