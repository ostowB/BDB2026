from break_detection import calculate_break_point, window_size,baseline
from data_prep import df_final, df_wr
import matplotlib.pyplot as plt

#view a random player & route
#name = "Quentin Johnston"
#route_type = "SLANT"
#attempt = 1 
#df_final_visual = df_final.loc[(df_final["display_name"] == name) & (df_final["route_ran"]==route_type)]

#or view a random index 
index = 105
df_final_visual = df_final.loc[[index]]

df_wr_visual = df_wr.loc[(df_wr["nfl_id"].isin(df_final_visual["nfl_id"])) & (df_wr["route_ran"].isin(df_final_visual["route_ran"]))]

print(df_wr_visual.iloc[0])
break_points = calculate_break_point(df_wr_visual.iloc[0]["dir"],window_size,baseline)
print(break_points)
route = df_wr_visual.iloc[0]
print(df_final_visual.iloc[0])

plt.figure(figsize=(10, 6))
plt.plot(route["x"], route["y"], marker=".", markersize=3)
for i in break_points:
    plt.scatter(route["x"][i], route["y"][i], color="red")
plt.xlabel("x")
plt.ylabel("y")
plt.title(f"{route['drill_name']} | NFL comparison: {df_final_visual.iloc[0]['team_coverage_type']}")
plt.axis("equal")  
plt.show()  