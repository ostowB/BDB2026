import pandas as pd 
import numpy as np
from scipy.stats import circstd
#import and seperate data
df = pd.read_csv("nfl-big-data-bowl-2027/combine_tracking.csv")
routes = ['POST_CORNER_ROUTE_RIGHT','SLANT_ROUTE_LEFT', 'SPEED_OUT_ROUTE_LEFT','CURL_ROUTE_RIGHT','COMEBACK_ROUTE_RIGHT','SLOT_SAIL_ROUTE_RIGHT', 'POST_CORNER_ROUTE_LEFT']
df_wr = df.loc[(df["drill_type"]=="SKILL_DRILLS_WR") & (df["drill_name"].isin(routes))].copy()
df_wr = df_wr.groupby(["event_id","nfl_id","draft_year","drill_type","drill_name","attempt","entity_type"]).agg({
"x":list, "y":list, "s":list, "a":list,"dis":list, "dir":list
}).reset_index()

def calculate_break_point(angle_list,window_size): 
    variability = []
    angle_list = angle_list.copy()
    for i in range(len(angle_list)):
        angle_list[i] = np.radians(angle_list[i])
    for i in range(len(angle_list)+1-window_size): 
        window = angle_list[i:i + window_size]
        sd = circstd(
            window,
            high=360,
            low=0,
        )
        variability.append(sd)
    baseline = np.median(variability)
    threshold = baseline * 3
    break_points = []
    for i in range(len(variability)): 
        if variability[i] > threshold: 
            break_points.append(i)
    return break_points

points = calculate_break_point(df_wr.iloc[300]["dir"],5)
print(points)
for i in points: 
    print(df_wr.iloc[300]["dir"][i])
      