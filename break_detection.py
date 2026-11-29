import pandas as pd 
import numpy as np
from scipy.stats import circmean
import matplotlib.pyplot as plt
#import and seperate data
df = pd.read_csv("nfl-big-data-bowl-2027/combine_tracking.csv")
routes = ['POST_CORNER_ROUTE_RIGHT','SLANT_ROUTE_LEFT', 'SPEED_OUT_ROUTE_LEFT','CURL_ROUTE_RIGHT','COMEBACK_ROUTE_RIGHT','SLOT_SAIL_ROUTE_RIGHT', 'POST_CORNER_ROUTE_LEFT']
df_wr = df.loc[(df["drill_type"]=="SKILL_DRILLS_WR") & (df["drill_name"].isin(routes))].copy()
df_wr = df_wr.groupby(["event_id","nfl_id","draft_year","drill_type","drill_name","attempt","entity_type"]).agg({
"x":list, "y":list, "s":list, "a":list,"dis":list, "dir":list
}).reset_index()

def calculate_break_point(angle_list,window_size): 
    break_indices = []
    angle_list = angle_list.copy()
    max_angular_diff = 0
    max_index = 0 
    #find the index of the frame with the greatest cut
    for i in range(window_size,len(angle_list)+1-window_size): 
        before = angle_list[i-window_size:i]
        after = angle_list[i+1:i+window_size+1]
        before_avg = circmean(before, high=360, low=0)
        after_avg = circmean(after, high=360, low=0)
        angular_diff = (after_avg - before_avg + 180) % 360 - 180
        if abs(angular_diff)>abs(max_angular_diff): 
            max_angular_diff = angular_diff
            max_index = i 
    break_indices.append(max_index)
    baseline = 20 #this baseline should be fixed but idk to value
    #foward loop to get nearby frame indices
    m = max_index
    while m < len(angle_list) - window_size:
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
    while n>=window_size:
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

#testing function/visualization
points = calculate_break_point(df_wr.iloc[9]["dir"],5) #How many frames before should I 
#look at? How do I decide upon this?
print(points)
route = df_wr.iloc[9]

plt.figure(figsize=(10, 6))
plt.plot(route["y"], route["x"], marker=".", markersize=3)

for i in points:
    plt.scatter(route["y"][i], route["x"][i], color="red")

plt.xlabel("X")
plt.ylabel("Y")
plt.title(route["drill_name"])
plt.axis("equal")
plt.show()    