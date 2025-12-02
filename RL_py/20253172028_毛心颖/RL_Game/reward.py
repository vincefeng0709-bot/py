from typing import Dict, Any


def reward(env, ctx: Dict[str, Any]) -> float:
    r = 0.0

    chests_rem = ctx["remaining_count"]
    collected_count = ctx["collected_count"]

    r -= 0.01
    if ctx["blocked"]:
        return -20.0
    if ctx["cycle"]:
        return -30.0
    if ctx["revisited_taken_pos"]:
        r -= 3.0

    if not ctx["visited_before"]:
        r += 4.0

    if ctx["picked_id"] is not None:
        r += 120.0 + (10 - chests_rem) * 25.0

    if ctx["reached_goal"]:
        r += 200.0 + (500 - ctx["step_count"]) * 0.2
        if collected_count < 10:
            r -= 80.0 * (10 - collected_count)

    elif ctx["timeout"]:
        r -= 100.0

    else:
        if chests_rem == 0:
            diff = ctx["distance_to_goal_before"] - \
                ctx["distance_to_goal_after"]
            r += diff * 12.0

    return float(r)
