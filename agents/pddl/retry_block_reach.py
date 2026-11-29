"""Did the shot reach a block that can fall onto a pig, and what did the block do?

Used on train retries. When the bird hit and moved a block sitting above a pig,
the shot already found the right route (e.g. falling_t02: the 20 px slot over a
covered pig), so the retry should stay close to that shot instead of jumping
±6° away. run_20261122_142232: first planner shots entered the slot 25/27, the
±6° retries 1/40.

Works on the raw GT tracks (PDDL y, floor 360), same format as log/gt_tracks.
"""
from typing import Optional

import numpy as np

_SKIP_PREFIXES = ("hill", "pig", "sling", "ground")

# A block counts as reached when the bird centre came within
# r_bird + half the block's longer side + this many px of the block centre.
CONTACT_SLACK_PX = 3.0
MIN_BLOCK_MOVE_PX = 3.0
# Only blocks above the pig and this close horizontally (a fall can reach it).
MAX_PIG_DX_PX = 80.0
STUCK_MAX_DROP_PX = 6.0
OVERSHOOT_TRAVEL_PX = 50.0


def _is_bird(key: str) -> bool:
    return "bird" in key.lower()


def _dims(objects: dict, key: str, default=(14.0, 14.0)):
    d = objects.get(key)
    if isinstance(d, (list, tuple)) and len(d) >= 2:
        return float(d[0]), float(d[1])
    return default


def classify_block_reach(trajectories: dict, objects: dict, bird_key: Optional[str]) -> Optional[dict]:
    """Return None when the bird did not move a block above a pig; else
    {block, travel, drop, outcome, pig_dx} with outcome in
    'stuck' (moved, stayed on its support), 'short' (fell, ended left of the pig),
    'overshot' (pushed far past / knocked back), 'on_pig' (ended over the pig)."""
    if not trajectories or not bird_key or not trajectories.get(bird_key):
        return None
    bird = np.asarray(trajectories[bird_key], dtype=float)
    r_bird = min(_dims(objects, bird_key)) / 2.0
    pigs = [(k, t) for k, t in trajectories.items() if k.startswith("pig") and t]
    if not pigs:
        return None

    best = None  # (contact_frame, key)
    for key, track in trajectories.items():
        if not track or key.startswith(_SKIP_PREFIXES) or _is_bird(key):
            continue
        t = np.asarray(track, dtype=float)
        if t.ndim != 2 or len(t) < 2:
            continue
        moved = float(np.max(np.hypot(t[:, 0] - t[0, 0], t[:, 1] - t[0, 1])))
        if moved < MIN_BLOCK_MOVE_PX:
            continue
        reach = r_bird + max(_dims(objects, key)) / 2.0 + CONTACT_SLACK_PX
        n = min(len(t), len(bird))
        d = np.hypot(bird[:n, 0] - t[:n, 0], bird[:n, 1] - t[:n, 1])
        hit = np.nonzero(d <= reach)[0]
        if hit.size == 0:
            continue
        if best is None or hit[0] < best[0]:
            best = (int(hit[0]), key)
    if best is None:
        return None

    key = best[1]
    t = np.asarray(trajectories[key], dtype=float)
    x0, y0 = t[0]
    # nearest pig the block sits above
    cands = [(abs(p[0][0] - x0), k, p) for k, p in pigs if p[0][1] < y0 and abs(p[0][0] - x0) <= MAX_PIG_DX_PX]
    if not cands:
        return None
    _, pig_key, pig = min(cands, key=lambda c: c[0])
    px, py = float(pig[0][0]), float(pig[0][1])
    # Only the lowest block over this pig counts (the one that can drop onto it).
    # Knocking a block off a roof higher up is a different route
    # (run_20261122_142232: 13 above-slot shots hit roof blocks).
    lowest = None
    for k, tr in trajectories.items():
        if not tr or k.startswith(_SKIP_PREFIXES) or _is_bird(k):
            continue
        bx, by = float(tr[0][0]), float(tr[0][1])
        if by > py and abs(bx - px) <= MAX_PIG_DX_PX and (lowest is None or by < lowest[0]):
            lowest = (by, k)
    if lowest is None or lowest[1] != key:
        return None
    r_pig = min(_dims(objects, pig_key, (8.0, 8.0))) / 2.0
    side = 1.0 if px >= x0 else -1.0  # push direction that heads toward the pig

    xe, ye = t[-1]
    travel = float(np.max(side * (t[:, 0] - x0)))
    drop = float(y0 - ye)
    end_dx = side * (xe - px)  # >0: past the pig, <0: short of it
    half_w = max(_dims(objects, key)) / 2.0

    if travel > OVERSHOOT_TRAVEL_PX or side * (xe - x0) < -8.0:
        outcome = "overshot"
    elif drop < STUCK_MAX_DROP_PX:
        outcome = "stuck"
    elif abs(end_dx) <= r_pig + half_w:
        outcome = "on_pig"
    elif end_dx > 0:
        outcome = "overshot"
    else:
        outcome = "short"
    return {
        "block": key,
        "pig": pig_key,
        "contact_frame": best[0],
        "travel": round(travel, 1),
        "drop": round(drop, 1),
        "pig_dx": round(side * (px - x0), 1),
        "end_dx": round(end_dx, 1),
        "outcome": outcome,
    }
