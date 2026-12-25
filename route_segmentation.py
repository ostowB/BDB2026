FRAME_SECONDS = 0.1
MIN_START_SPEED_YPS = 2.0
# Provisional inclusive ranges for the midpoint of a turn, in downfield yards.
BREAK_DEPTH_YARDS = {
    "SLANT": [2, 7],
    "OUT": [5, 15],
    "HITCH": [9, 14],
}
# Signed heading change for the current Combine drills. Both Out labels turn left.
EXPECTED_DIRECTION = {"SLANT": 1, "OUT": -1, "HITCH": -1}

def find_curl_end(angles, x, first, last):
    """Find the first negative turn through 270° (toward the start of the route)."""
    for i in range(first, last):
        if x[i + 1] - x[0] < BREAK_DEPTH_YARDS["HITCH"][0]:
            continue
        # A turn from 5° to 260° crosses 360° before reaching 270°.
        change = (angles[i + 1] - angles[i] + 180) % 360 - 180
        distance_to_down = (angles[i] - 270) % 360
        if change < 0 and distance_to_down <= -change:
            return i if distance_to_down <= -change / 2 else i + 1
    return None

def segment_route(angles, speeds, x, route_ran, min_start_speed=MIN_START_SPEED_YPS):
    """Return [stem, break, exit] as three lists of zero-based frame indices.
    Inputs are headings in degrees, speeds in yards/second, downfield x in
    yards and the mapped route (SLANT, OUT or HITCH).
    Each interval belongs to its ending frame. Frame zero starts the stem.
    If no break is detected, all frames stay in the stem.
    """
    if not len(x) == len(speeds) == len(angles):
        raise ValueError("Expected one speed and x coordinate per direction frame.")

    #Allows you to segment go routes into just a stem
    if route_ran == "GO": 
        return [list(range(len(angles))),[],[]]
    
    min_depth, max_depth = BREAK_DEPTH_YARDS[route_ran]
    expected_direction = EXPECTED_DIRECTION[route_ran]

    # Wait for the receiver to get moving. Keep later braking in the search.
    first_running_frame = 0
    while first_running_frame < len(speeds) and speeds[first_running_frame] < min_start_speed:
        first_running_frame += 1

    # Skip trailing slow frames without filtering out braking within the route.
    last_running_frame = len(speeds) - 1
    while last_running_frame >= first_running_frame and speeds[last_running_frame] < min_start_speed:
        last_running_frame -= 1

    # Velocity at index i describes the turn from frame i to frame i + 1.
    angular_velocities = []
    for i in range(len(angles) - 1):
        change = (angles[i + 1] - angles[i] + 180) % 360 - 180
        angular_velocities.append(change / FRAME_SECONDS)
    # If no candidate improves on straight movement, return no break.
    lowest_cost = sum(velocity ** 2 for velocity in angular_velocities)
    break_points = []
    # Leave one or more intervals for both the stem and the exit.
    # Interval i ends at frame i + 1, so last_running_frame is the exclusive limit.
    stop = min(last_running_frame, len(angular_velocities) - 1)
    curl_end = None
    if route_ran == "HITCH":
        curl_end = find_curl_end(angles, x, first_running_frame, stop)
    for start in range(max(1, first_running_frame), stop):
        for end in range(start, stop):
            # For looping curls, the rest of the circle belongs to the exit.
            if curl_end is not None and end + 1 != curl_end:
                continue
            # The turn spans frames start through end + 1. Check its center
            # so a valid cut can begin or finish outside the depth window.
            midpoint = (start + end + 1) // 2
            depth = x[midpoint] - x[0]
            if not min_depth <= depth <= max_depth:
                continue
            turn = angular_velocities[start:end + 1]
            # Require the correct net turn, allowing brief corrections within it.
            velocity_sum = sum(turn)
            if velocity_sum * expected_direction <= 0:
                continue
            stem = angular_velocities[:start]
            exit_segment = angular_velocities[end + 1:]
            # Stem and exit should stay near zero. The turn has its own mean.
            mean_velocity = velocity_sum / len(turn)
            stem_cost = sum(velocity ** 2 for velocity in stem)
            break_cost = sum((velocity - mean_velocity) ** 2 for velocity in turn)
            exit_cost = sum(velocity ** 2 for velocity in exit_segment)
            # Sum and compare costs.
            total_cost = stem_cost + break_cost + exit_cost
            if total_cost < lowest_cost:
                lowest_cost = total_cost
                break_points = list(range(start + 1, end + 2))

    if not break_points:
        return [list(range(len(angles))), [], []]
    stem_points = list(range(break_points[0]))
    exit_points = list(range(break_points[-1] + 1, len(angles)))
    return [stem_points, break_points, exit_points]