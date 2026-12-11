"""Metric 4-way intersection geometry and smooth turning path evaluation."""

from __future__ import annotations

import math
from typing import Dict, Tuple

from models import Approach, TurnType

# World metric geometry centered at (0, 0) with +x = East, +y = South
WORLD_HALF: float = 70.0
LANE_W: float = 4.4
MEDIAN_HALF: float = 0.5
ROAD_HALF: float = 9.3  # 0.5 + 2 * 4.4

CROSSWALK_START: float = 9.5
CROSSWALK_END: float = 12.7
STOP_OFFSET: float = 14.0

SPAWN_DIST: float = 78.0
EXIT_DIST: float = 82.0

S_STOP: float = SPAWN_DIST - STOP_OFFSET  # 64.0 m
S_BOX_START: float = SPAWN_DIST - ROAD_HALF  # 68.7 m
S_BOX_END: float = SPAWN_DIST + ROAD_HALF  # 87.3 m
DETECTION_RANGE: float = 68.0

INNER_OFFSET: float = MEDIAN_HALF + LANE_W * 0.5  # 2.7 m (lane 0)
OUTER_OFFSET: float = MEDIAN_HALF + LANE_W * 1.5  # 7.1 m (lane 1)

# Unit direction vector (dx, dy) along vehicle travel and right-hand normal (-dy, dx)
APPROACH_DIR: Dict[Approach, Tuple[float, float]] = {
    Approach.NORTH: (0.0, 1.0),   # Enters from North, heads South
    Approach.EAST: (-1.0, 0.0),   # Enters from East, heads West
    Approach.SOUTH: (0.0, -1.0),  # Enters from South, heads North
    Approach.WEST: (1.0, 0.0),    # Enters from West, heads East
}

APPROACH_RIGHT: Dict[Approach, Tuple[float, float]] = {
    app: (-dy, dx) for app, (dx, dy) in APPROACH_DIR.items()
}

# Precomputed arc parameters
_RIGHT_U_START: float = -10.5
_RIGHT_R_START: float = OUTER_OFFSET  # 7.1
_RIGHT_RADIUS: float = 3.4
_RIGHT_U_CENTER: float = _RIGHT_U_START  # -10.5
_RIGHT_R_CENTER: float = _RIGHT_R_START + _RIGHT_RADIUS  # 10.5
_RIGHT_ARC_LEN: float = 0.5 * math.pi * _RIGHT_RADIUS
_RIGHT_S_START: float = SPAWN_DIST + _RIGHT_U_START  # 67.5
_RIGHT_S_END: float = _RIGHT_S_START + _RIGHT_ARC_LEN

_LEFT_U_START: float = -ROAD_HALF  # -9.3
_LEFT_R_START: float = INNER_OFFSET  # 2.7
_LEFT_RADIUS: float = 12.0
_LEFT_U_CENTER: float = _LEFT_U_START  # -9.3
_LEFT_R_CENTER: float = _LEFT_R_START - _LEFT_RADIUS  # -9.3
_LEFT_ARC_LEN: float = 0.5 * math.pi * _LEFT_RADIUS
_LEFT_S_START: float = SPAWN_DIST + _LEFT_U_START  # 68.7
_LEFT_S_END: float = _LEFT_S_START + _LEFT_ARC_LEN


def lane_offset(lane: int) -> float:
    """Return lateral offset from road centerline along right-hand normal."""
    return INNER_OFFSET if lane == 0 else OUTER_OFFSET


def evaluate_pose(
    approach: Approach, lane: int, turn: TurnType, s: float
) -> Tuple[float, float, float, float, float, bool]:
    """Evaluate vehicle pose in world coordinates from path distance ``s``.

    Returns ``(x, y, heading_rad, speed_cap, s_exit, past_intersection)``.
    """
    dx, dy = APPROACH_DIR[approach]
    rx, ry = APPROACH_RIGHT[approach]

    if turn == TurnType.RIGHT and lane == 1:
        s_exit = _RIGHT_S_END + (EXIT_DIST - 10.5)
        if s <= _RIGHT_S_START:
            u = s - SPAWN_DIST
            r = OUTER_OFFSET
            du, dr = 1.0, 0.0
            # Ease speed softly in the last 12m before the right turn curve
            if s >= _RIGHT_S_START - 12.0:
                frac = max(0.0, min(1.0, (_RIGHT_S_START - s) / 12.0))
                speed_cap = 7.5 + 6.5 * frac
            else:
                speed_cap = math.inf
            past_intersection = False
        elif s <= _RIGHT_S_END:
            phi = (s - _RIGHT_S_START) / _RIGHT_RADIUS
            u = _RIGHT_U_CENTER + _RIGHT_RADIUS * math.sin(phi)
            r = _RIGHT_R_CENTER - _RIGHT_RADIUS * math.cos(phi)
            du = math.cos(phi)
            dr = math.sin(phi)
            speed_cap = 7.5
            past_intersection = False
        else:
            ds = s - _RIGHT_S_END
            u = -OUTER_OFFSET
            r = _RIGHT_R_CENTER + ds
            du, dr = 0.0, 1.0
            speed_cap = math.inf
            past_intersection = s > (_RIGHT_S_END + 1.0)

    elif turn == TurnType.LEFT and lane == 0:
        s_exit = _LEFT_S_END + (EXIT_DIST - ROAD_HALF)
        if s <= _LEFT_S_START:
            u = s - SPAWN_DIST
            r = INNER_OFFSET
            du, dr = 1.0, 0.0
            if s >= _LEFT_S_START - 12.0:
                frac = max(0.0, min(1.0, (_LEFT_S_START - s) / 12.0))
                speed_cap = 10.0 + 4.5 * frac
            else:
                speed_cap = math.inf
            past_intersection = False
        elif s <= _LEFT_S_END:
            phi = (s - _LEFT_S_START) / _LEFT_RADIUS
            u = _LEFT_U_CENTER + _LEFT_RADIUS * math.sin(phi)
            r = _LEFT_R_CENTER + _LEFT_RADIUS * math.cos(phi)
            du = math.cos(phi)
            dr = -math.sin(phi)
            speed_cap = 10.0
            past_intersection = False
        else:
            ds = s - _LEFT_S_END
            u = INNER_OFFSET
            r = _LEFT_R_CENTER - ds
            du, dr = 0.0, -1.0
            speed_cap = math.inf
            past_intersection = s > (_LEFT_S_END + 1.0)

    else:
        # Straight path (default for all lanes)
        u = s - SPAWN_DIST
        r = lane_offset(lane)
        du, dr = 1.0, 0.0
        speed_cap = math.inf
        s_exit = SPAWN_DIST + EXIT_DIST
        past_intersection = s > S_BOX_END

    x = u * dx + r * rx
    y = u * dy + r * ry
    vx = du * dx + dr * rx
    vy = du * dy + dr * ry
    heading = math.atan2(vy, vx)

    return x, y, heading, speed_cap, s_exit, past_intersection
