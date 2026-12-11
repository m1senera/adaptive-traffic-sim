"""Expanded 6-junction Chord Road arterial corridor with Corporate Office, 2 Hospitals, Fire Station, and Zebra Crossings."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from algorithm_1_best import select_emergency_approach
from controller import TrafficSignalController, get_algorithms_info, is_algorithm_implemented
from datasets import DEFAULT_MODAL_MIX, normalize_modal_mix
from geometry import INNER_OFFSET, LANE_W, MEDIAN_HALF, OUTER_OFFSET, ROAD_HALF, STOP_OFFSET
from models import (
    CLOCKWISE_APPROACHES,
    VEHICLE_SPECS,
    Approach,
    ApproachMetrics,
    ControlPolicy,
    PhaseState,
    SignalColor,
    SignalConfig,
    TurnType,
    VehicleType,
    get_time_period,
)

# World bounds for the expanded 6-junction city map (meters)
MAP_X_MIN: float = -440.0
MAP_X_MAX: float = 440.0
MAP_Y_MIN: float = -365.0
MAP_Y_MAX: float = 365.0

CROSSWALK_MID: float = 11.1

# Smooth throughput caps so the simulator never overloads or gridlocks
MAX_ACTIVE_VEHICLES: int = 65
MAX_SEGMENT_VEHICLES: int = 5
MAX_ACTIVE_PEDS: int = 36
MAX_MANUAL_BURST: int = 3

_CORRIDOR_PALETTE: Dict[VehicleType, Tuple[List[str], List[str], List[str]]] = {
    VehicleType.CAR: (
        ["#3b82f6", "#64748b", "#e2e8f0", "#0ea5e9", "#14b8a6", "#6366f1", "#94a3b8"],
        ["#1e293b"],
        ["sedan", "hatch"],
    ),
    VehicleType.SCOOTER: (
        ["#2dd4bf", "#f59e0b", "#38bdf8", "#a78bfa", "#fb7185"],
        ["#0f172a"],
        ["scooter"],
    ),
    VehicleType.BIKE: (
        ["#f97316", "#facc15", "#22c55e", "#ef4444", "#06b6d4"],
        ["#111827"],
        ["bike"],
    ),
    VehicleType.HEAVY: (
        ["#d97706", "#ca8a04", "#0284c7", "#475569", "#b45309"],
        ["#e2e8f0"],
        ["truck", "bus"],
    ),
    VehicleType.AMBULANCE: (["#f8fafc"], ["#ef4444"], ["ambulance"]),
    VehicleType.FIRE_TRUCK: (["#dc2626"], ["#fbbf24"], ["fire_truck"]),
}

_PED_COLORS: List[str] = ["#f8fafc", "#38bdf8", "#facc15", "#f472b6", "#34d399", "#fb923c"]


@dataclass(frozen=True)
class JunctionMeta:
    """Metadata for a signalized intersection in the expanded arterial network."""

    jid: str
    name: str
    short_name: str
    x: float
    y: float
    ped_rate: float
    is_office_corridor: bool = False


JUNCTIONS: Dict[str, JunctionMeta] = {
    "J1": JunctionMeta("J1", "Shivanagar Flyover / 60 Feet & 41st Cross", "J1 Shivanagar", 0.0, -220.0, 7.0, False),
    "J2": JunctionMeta("J2", "1st Main & 60th Cross (Rama Mandira)", "J2 60th Cross", 0.0, -110.0, 10.0, False),
    "J3": JunctionMeta("J3", "Central Chord Rd & Tech Park Blvd", "J3 Tech Blvd", 0.0, 0.0, 9.0, True),
    "J4": JunctionMeta("J4", "5th Main (Fire Stn) & Temple Rd", "J4 5th Main", 0.0, 110.0, 8.0, False),
    "J5": JunctionMeta("J5", "Magadi Main Rd & GT World Mall", "J5 Magadi/Mall", 0.0, 220.0, 14.0, False),
    "J6": JunctionMeta("J6", "Dr Rajkumar Cross & Corporate Office Gate", "J6 Office", 210.0, 0.0, 13.0, True),
}
JUNCTION_ORDER: List[str] = ["J1", "J2", "J3", "J4", "J5", "J6"]


@dataclass(frozen=True)
class RoadSegment:
    """Directed drivable 2-lane carriageway segment."""

    seg_id: str
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    dx: float
    dy: float
    rx: float
    ry: float
    length: float
    is_main: bool
    from_node: str
    to_node: str
    approach_at_end: Optional[Approach]


def _make_seg(
    seg_id: str,
    name: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    is_main: bool,
    from_node: str,
    to_node: str,
    approach_at_end: Optional[Approach],
) -> RoadSegment:
    vx = x1 - x0
    vy = y1 - y0
    length = math.hypot(vx, vy)
    dx = vx / length
    dy = vy / length
    rx, ry = -dy, dx
    return RoadSegment(
        seg_id=seg_id,
        name=name,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        dx=dx,
        dy=dy,
        rx=rx,
        ry=ry,
        length=length,
        is_main=is_main,
        from_node=from_node,
        to_node=to_node,
        approach_at_end=approach_at_end,
    )


def _build_segments() -> Dict[str, RoadSegment]:
    segs: List[RoadSegment] = [
        # Main Chord Rd Southbound
        _make_seg("N0_J1", "Chord Rd (Shivanagar North)", 0.0, -340.0, 0.0, -220.0, True, "N0", "J1", Approach.NORTH),
        _make_seg("J1_J2", "Chord Rd (Shivanagar Flyover)", 0.0, -220.0, 0.0, -110.0, True, "J1", "J2", Approach.NORTH),
        _make_seg("J2_J3", "Chord Rd (Central North)", 0.0, -110.0, 0.0, 0.0, True, "J2", "J3", Approach.NORTH),
        _make_seg("J3_J4", "Chord Rd (Central South)", 0.0, 0.0, 0.0, 110.0, True, "J3", "J4", Approach.NORTH),
        _make_seg("J4_J5", "Chord Rd (Magadi Approach)", 0.0, 110.0, 0.0, 220.0, True, "J4", "J5", Approach.NORTH),
        _make_seg("J5_S0", "Chord Rd (Kemparpura)", 0.0, 220.0, 0.0, 340.0, True, "J5", "S0", None),
        # Main Chord Rd Northbound
        _make_seg("S0_J5", "Chord Rd (Kemparpura)", 0.0, 340.0, 0.0, 220.0, True, "S0", "J5", Approach.SOUTH),
        _make_seg("J5_J4", "Chord Rd (Magadi Approach)", 0.0, 220.0, 0.0, 110.0, True, "J5", "J4", Approach.SOUTH),
        _make_seg("J4_J3", "Chord Rd (Central South)", 0.0, 110.0, 0.0, 0.0, True, "J4", "J3", Approach.SOUTH),
        _make_seg("J3_J2", "Chord Rd (Central North)", 0.0, 0.0, 0.0, -110.0, True, "J3", "J2", Approach.SOUTH),
        _make_seg("J2_J1", "Chord Rd (Shivanagar Flyover)", 0.0, -110.0, 0.0, -220.0, True, "J2", "J1", Approach.SOUTH),
        _make_seg("J1_N0", "Chord Rd (Shivanagar North)", 0.0, -220.0, 0.0, -340.0, True, "J1", "N0", None),
    ]

    # West cross branches for J1..J5
    w_names = {
        1: "60 Feet Rd (W)",
        2: "1st Main Rd (W)",
        3: "Dasarahalli Main (W)",
        4: "5th Main Rd (W)",
        5: "Magadi / Chord (W)",
    }
    for idx in range(1, 6):
        jid = f"J{idx}"
        jy = JUNCTIONS[jid].y
        segs.extend(
            [
                _make_seg(f"W{idx}_{jid}", w_names[idx], -380.0, jy, 0.0, jy, False, f"W{idx}", jid, Approach.WEST),
                _make_seg(f"{jid}_W{idx}", w_names[idx], 0.0, jy, -380.0, jy, False, jid, f"W{idx}", None),
            ]
        )

    # East cross branches for J1, J2, J4, J5
    e_names = {
        1: "41st Cross Rd (E)",
        2: "60th Cross Rd (E)",
        4: "Manjunatha Temple Rd (E)",
        5: "Magadi Main Rd (E)",
    }
    for idx in (1, 2, 4, 5):
        jid = f"J{idx}"
        jy = JUNCTIONS[jid].y
        segs.extend(
            [
                _make_seg(f"E{idx}_{jid}", e_names[idx], 380.0, jy, 0.0, jy, False, f"E{idx}", jid, Approach.EAST),
                _make_seg(f"{jid}_E{idx}", e_names[idx], 0.0, jy, 380.0, jy, False, jid, f"E{idx}", None),
            ]
        )

    # Tech Park Blvd connecting J3 (0,0) <-> J6 (210,0) <-> Corporate Office (390,0) + J6 N/S collectors
    segs.extend(
        [
            _make_seg("J3_J6", "Tech Park Blvd (Inward)", 0.0, 0.0, 210.0, 0.0, True, "J3", "J6", Approach.WEST),
            _make_seg("J6_J3", "Tech Park Blvd (Outward)", 210.0, 0.0, 0.0, 0.0, True, "J6", "J3", Approach.EAST),
            _make_seg("E6_J6", "Corporate Office Drive", 390.0, 0.0, 210.0, 0.0, False, "E6", "J6", Approach.EAST),
            _make_seg("J6_E6", "Corporate Office Drive", 210.0, 0.0, 390.0, 0.0, False, "J6", "E6", None),
            _make_seg("N6_J6", "Dr Rajkumar Cross (N)", 210.0, -85.0, 210.0, 0.0, False, "N6", "J6", Approach.NORTH),
            _make_seg("J6_N6", "Dr Rajkumar Cross (N)", 210.0, 0.0, 210.0, -85.0, False, "J6", "N6", None),
            _make_seg("S6_J6", "Dr Rajkumar Cross (S)", 210.0, 85.0, 210.0, 0.0, False, "S6", "J6", Approach.SOUTH),
            _make_seg("J6_S6", "Dr Rajkumar Cross (S)", 210.0, 0.0, 210.0, 85.0, False, "J6", "S6", None),
        ]
    )
    return {s.seg_id: s for s in segs}


SEGMENTS: Dict[str, RoadSegment] = _build_segments()

INBOUND_SEG: Dict[Tuple[str, Approach], str] = {
    (s.to_node, s.approach_at_end): s.seg_id
    for s in SEGMENTS.values()
    if s.to_node in JUNCTIONS and s.approach_at_end is not None
}

OUTBOUND_SEGS: Dict[str, List[str]] = {
    jid: [s.seg_id for s in SEGMENTS.values() if s.from_node == jid] for jid in JUNCTION_ORDER
}

# Rich branching secondary neighborhood streets spanning the expanded city map
TREE_BRANCHES: List[Dict[str, Any]] = [
    {"name": "Thimmaiah Rd", "points": [[-175, -220], [-165, -280], [-145, -345]], "width": 7.0},
    {"name": "2nd Main NW", "points": [[-265, -220], [-275, -268], [-292, -315]], "width": 5.5},
    {"name": "8th B Main Rd", "points": [[-380, -295], [-265, -295], [-170, -290]], "width": 5.5},
    {"name": "1st Main (Upper)", "points": [[-380, -330], [-210, -326], [-80, -335]], "width": 5.0},
    {"name": "4th Main Rd", "points": [[-115, -220], [-115, -110], [-115, 0], [-115, 110]], "width": 5.5},
    {"name": "2nd Main West", "points": [[-185, -220], [-185, -110], [-185, 0]], "width": 5.0},
    {"name": "3rd Main Rd", "points": [[-88, 110], [-88, 220], [-95, 315]], "width": 5.5},
    {"name": "Agrahara Main", "points": [[-275, -110], [-320, -60], [-375, -35]], "width": 5.5},
    {"name": "Dasarahalli Cross", "points": [[-305, 0], [-305, 55], [-365, 65]], "width": 5.0},
    {"name": "Veeresh Link", "points": [[-205, 110], [-205, 175], [-285, 192]], "width": 5.0},
    {"name": "2nd Main SW", "points": [[-215, 220], [-255, 285], [-295, 345]], "width": 6.0},
    {"name": "9th Main Rd", "points": [[-380, 290], [-255, 318], [-145, 335]], "width": 5.0},
    {"name": "6th Main Rd", "points": [[-325, 220], [-348, 265], [-375, 290]], "width": 4.8},
    {"name": "Dr Rajkumar Rd", "points": [[165, -345], [210, -220], [210, -110], [210, -85]], "width": 8.0},
    {"name": "Dr Rajkumar South", "points": [[210, 85], [210, 110], [230, 220], [255, 345]], "width": 8.0},
    {"name": "2nd Main East", "points": [[275, -220], [285, -110], [295, 110], [305, 220]], "width": 6.0},
    {"name": "Rama Mandira Cross", "points": [[135, -110], [135, -172], [210, -172]], "width": 5.0},
    {"name": "Temple 2nd Cross", "points": [[155, 110], [155, 55], [210, 55]], "width": 5.0},
    {"name": "Tech Park Loop N", "points": [[275, 0], [275, -68], [355, -68], [355, 0]], "width": 5.2},
    {"name": "Tech Park Loop S", "points": [[275, 0], [275, 68], [355, 68], [355, 0]], "width": 5.2},
    {"name": "5th Cross SE", "points": [[240, 220], [275, 295], [305, 345]], "width": 5.5},
    {"name": "1st Main SE", "points": [[115, 220], [115, 305], [265, 318]], "width": 5.0},
    {"name": "Kemparpura Link", "points": [[0, 315], [-95, 315]], "width": 5.0},
    {"name": "West Ring Spur", "points": [[-365, -220], [-365, -110], [-365, 0], [-365, 110]], "width": 5.0},
]

PARKS: List[Dict[str, Any]] = [
    {"name": "Shivanagar Park", "x": -155.0, "y": -275.0, "w": 65.0, "h": 42.0, "kind": "park"},
    {"name": "Agrahara Lake", "x": -330.0, "y": -165.0, "w": 55.0, "h": 38.0, "kind": "water"},
    {"name": "Rajajinagar Oval", "x": 110.0, "y": -280.0, "w": 68.0, "h": 42.0, "kind": "park"},
    {"name": "Tech Park Green", "x": 145.0, "y": -55.0, "w": 46.0, "h": 34.0, "kind": "park"},
    {"name": "Kemparpura Park", "x": 165.0, "y": 270.0, "w": 62.0, "h": 38.0, "kind": "park"},
]

CITY_BLOCKS: List[List[float]] = [
    [-345, -275, 60, 34], [-95, -285, 55, 38], [55, -280, 42, 36], [235, -285, 62, 38],
    [-345, -185, 55, 34], [-255, -175, 52, 34], [-90, -175, 55, 36], [55, -175, 58, 36],
    [-165, -68, 42, 34], [55, -68, 52, 34], [245, -62, 48, 30],
    [-345, 38, 60, 34], [-175, 38, 48, 34], [55, 38, 56, 36], [245, 38, 50, 30],
    [-345, 145, 58, 36], [-175, 148, 55, 36], [55, 148, 62, 36], [245, 148, 58, 34],
    [-225, 255, 62, 36], [-68, 258, 46, 34], [55, 258, 48, 34],
]

METRO_CORRIDOR: List[List[float]] = [
    [-410.0, 245.0],
    [-190.0, 232.0],
    [-70.0, 224.0],
    [0.0, 232.0],
    [135.0, 212.0],
    [410.0, 204.0],
]

FACILITIES: List[Dict[str, Any]] = [
    {
        "id": "H1",
        "kind": "HOSPITAL",
        "name": "Hospital 1: Rajajinagar General",
        "short": "H1 Hospital",
        "x": 305.0,
        "y": -244.0,
        "seg_id": "E1_J1",
        "spawn_s": 75.0,
        "ret_seg": "J1_E1",
        "ret_s": 305.0,
    },
    {
        "id": "H2",
        "kind": "HOSPITAL",
        "name": "Hospital 2: Magadi Trauma",
        "short": "H2 Hospital",
        "x": 305.0,
        "y": 244.0,
        "seg_id": "E5_J5",
        "spawn_s": 75.0,
        "ret_seg": "J5_E5",
        "ret_s": 305.0,
    },
    {
        "id": "FS",
        "kind": "FIRE_STATION",
        "name": "Fire Station: Rajajinagar Rescue",
        "short": "Fire Station",
        "x": -285.0,
        "y": 86.0,
        "seg_id": "W4_J4",
        "spawn_s": 95.0,
        "ret_seg": "J4_W4",
        "ret_s": 285.0,
    },
]

CORPORATE_OFFICE: Dict[str, Any] = {
    "id": "OFFICE",
    "name": "Corporate Office Tech Park",
    "short": "Tech Park Office",
    "x": 325.0,
    "y": -38.0,
    "in_seg": "J6_E6",
    "in_s": 115.0,
    "out_seg": "E6_J6",
    "out_s": 65.0,
}

HOUSES: List[Dict[str, Any]] = [
    {
        "id": "HOUSE_1",
        "name": "Shivanagar House",
        "short": "House 1",
        "x": -240.0,
        "y": -242.0,
        "curb_y": -231.5,
        "out_seg": "J1_W1",
        "out_s": 240.0,
        "ret_seg": "W1_J1",
        "ret_s": 140.0,
    },
    {
        "id": "HOUSE_2",
        "name": "Agrahara House",
        "short": "House 2",
        "x": -240.0,
        "y": -132.0,
        "curb_y": -121.5,
        "out_seg": "J2_W2",
        "out_s": 240.0,
        "ret_seg": "W2_J2",
        "ret_s": 140.0,
    },
    {
        "id": "HOUSE_3",
        "name": "Rama Mandira House",
        "short": "House 3",
        "x": 245.0,
        "y": -88.0,
        "curb_y": -98.5,
        "out_seg": "J2_E2",
        "out_s": 245.0,
        "ret_seg": "E2_J2",
        "ret_s": 135.0,
    },
    {
        "id": "HOUSE_4",
        "name": "Dasarahalli House",
        "short": "House 4",
        "x": -215.0,
        "y": -22.0,
        "curb_y": -11.5,
        "out_seg": "J3_W3",
        "out_s": 215.0,
        "ret_seg": "W3_J3",
        "ret_s": 165.0,
    },
    {
        "id": "HOUSE_5",
        "name": "Temple Road House",
        "short": "House 5",
        "x": 255.0,
        "y": 132.0,
        "curb_y": 121.5,
        "out_seg": "J4_E4",
        "out_s": 255.0,
        "ret_seg": "E4_J4",
        "ret_s": 125.0,
    },
    {
        "id": "HOUSE_6",
        "name": "Magadi West House",
        "short": "House 6",
        "x": -240.0,
        "y": 198.0,
        "curb_y": 208.5,
        "out_seg": "J5_W5",
        "out_s": 240.0,
        "ret_seg": "W5_J5",
        "ret_s": 140.0,
    },
]

LANDMARKS: List[Dict[str, Any]] = [
    {"name": "Shivanagar Flyover", "x": 38.0, "y": -280.0, "kind": "road"},
    {"name": "Rama Mandira", "x": 135.0, "y": -145.0, "kind": "landmark"},
    {"name": "Fairfield Rajajinagar", "x": 300.0, "y": -145.0, "kind": "hotel"},
    {"name": "Manjunatha Temple", "x": 145.0, "y": 82.0, "kind": "landmark"},
    {"name": "Veeresh Theatre", "x": -185.0, "y": 148.0, "kind": "landmark"},
    {"name": "GT World Mall", "x": 92.0, "y": 246.0, "kind": "mall"},
    {"name": "Metro (M)", "x": -190.0, "y": 232.0, "kind": "metro"},
]

FACILITY_BY_ID: Dict[str, Dict[str, Any]] = {f["id"]: f for f in FACILITIES}
HOUSE_BY_ID: Dict[str, Dict[str, Any]] = {h["id"]: h for h in HOUSES}


def find_segment_route(start_seg_id: str, end_seg_id: str) -> List[str]:
    """Find shortest valid directed segment route from ``start_seg_id`` to ``end_seg_id``."""
    if start_seg_id == end_seg_id:
        return [start_seg_id]
    queue: deque[List[str]] = deque([[start_seg_id]])
    visited: set[str] = {start_seg_id}
    while queue:
        path = queue.popleft()
        cur = SEGMENTS[path[-1]]
        if cur.to_node not in JUNCTIONS:
            continue
        for nxt_id in OUTBOUND_SEGS[cur.to_node]:
            nxt = SEGMENTS[nxt_id]
            if abs(nxt.dx + cur.dx) < 0.1 and abs(nxt.dy + cur.dy) < 0.1:
                continue
            if nxt_id == end_seg_id:
                return path + [nxt_id]
            if nxt_id not in visited:
                visited.add(nxt_id)
                queue.append(path + [nxt_id])
    raise ValueError(f"No route from {start_seg_id} to {end_seg_id}")


def _bezier_eval(
    p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], t: float
) -> Tuple[float, float, float]:
    u = 1.0 - t
    x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
    y = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
    dx = 2.0 * u * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0])
    dy = 2.0 * u * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1])
    return x, y, math.atan2(dy, dx)


def _bezier_length(
    p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], steps: int = 16
) -> float:
    total = 0.0
    prev_x, prev_y, _ = _bezier_eval(p0, p1, p2, 0.0)
    for i in range(1, steps + 1):
        x, y, _ = _bezier_eval(p0, p1, p2, i / steps)
        total += math.hypot(x - prev_x, y - prev_y)
        prev_x, prev_y = x, y
    return max(total, 1.0)


def _turn_control_points(
    seg_in: RoadSegment, lane_in: int, seg_out: RoadSegment, lane_out: int
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], float, bool]:
    jx, jy = seg_in.x1, seg_in.y1
    r1 = INNER_OFFSET if lane_in == 0 else OUTER_OFFSET
    r2 = INNER_OFFSET if lane_out == 0 else OUTER_OFFSET
    dot = seg_in.dx * seg_out.dx + seg_in.dy * seg_out.dy
    p0 = (
        jx - ROAD_HALF * seg_in.dx + r1 * seg_in.rx,
        jy - ROAD_HALF * seg_in.dy + r1 * seg_in.ry,
    )
    p2 = (
        jx + ROAD_HALF * seg_out.dx + r2 * seg_out.rx,
        jy + ROAD_HALF * seg_out.dy + r2 * seg_out.ry,
    )
    if dot > 0.9:
        return p0, ((p0[0] + p2[0]) * 0.5, (p0[1] + p2[1]) * 0.5), p2, 2.0 * ROAD_HALF, True
    p1 = (
        jx + r1 * seg_in.rx + r2 * seg_out.rx,
        jy + r1 * seg_in.ry + r2 * seg_out.ry,
    )
    return p0, p1, p2, _bezier_length(p0, p1, p2), False


def _classify_turn(seg_in: RoadSegment, seg_out: RoadSegment) -> TurnType:
    cross = seg_in.dx * seg_out.dy - seg_in.dy * seg_out.dx
    if abs(cross) < 0.25:
        return TurnType.STRAIGHT
    return TurnType.RIGHT if cross > 0 else TurnType.LEFT


@dataclass
class Pedestrian:
    """Pedestrian waiting on a curb or crossing a zebra crosswalk."""

    pid: int
    junction_id: str
    side: Approach
    direction: int
    lateral_offset: float
    progress: float
    speed: float
    state: str
    wait_time: float
    color: str
    walk_phase: float

    def world_pos(self) -> Tuple[float, float]:
        jm = JUNCTIONS[self.junction_id]
        if self.side == Approach.NORTH:
            lx, ly, tx, ty = 0.0, -1.0, 1.0, 0.0
        elif self.side == Approach.SOUTH:
            lx, ly, tx, ty = 0.0, 1.0, 1.0, 0.0
        elif self.side == Approach.EAST:
            lx, ly, tx, ty = 1.0, 0.0, 0.0, 1.0
        else:
            lx, ly, tx, ty = -1.0, 0.0, 0.0, 1.0

        dist_from_center = CROSSWALK_MID + self.lateral_offset
        across = self.progress * self.direction
        return (
            jm.x + lx * dist_from_center + tx * across,
            jm.y + ly * dist_from_center + ty * across,
        )


@dataclass
class NetworkVehicle:
    """Vehicle traversing a multi-segment route across the arterial corridor."""

    vid: int
    vtype: VehicleType
    route: List[str]
    seg_idx: int
    lane: int
    next_lane: int
    s: float
    v: float
    a: float
    variant: str
    color: str
    accent_color: str
    v_desired_factor: float
    reaction_jitter: float
    is_stopped: bool
    triggered_to_go: bool
    reaction_remaining: float
    wait_time: float
    entered_time: float
    braking: bool = False
    first_move_time: Optional[float] = None
    facility_origin: Optional[str] = None
    route_points: List[List[float]] = field(default_factory=list)
    mission_phase: Optional[str] = None
    mission_house_id: Optional[str] = None
    mission_house_name: str = ""
    mission_facility_id: Optional[str] = None
    mission_target_s: Optional[float] = None
    mission_dwell_remaining: float = 0.0
    return_route: List[str] = field(default_factory=list)
    return_start_s: float = 0.0
    return_target_s: float = 0.0
    on_scene_xy: Optional[Tuple[float, float]] = None
    is_office_commuter: bool = False

    @property
    def spec(self):
        return VEHICLE_SPECS[self.vtype]

    @property
    def length(self) -> float:
        return self.spec.length

    @property
    def width(self) -> float:
        return self.spec.width

    @property
    def is_emergency(self) -> bool:
        return self.spec.is_emergency

    @property
    def current_seg_id(self) -> str:
        return self.route[self.seg_idx]


def evaluate_network_pose(veh: NetworkVehicle) -> Tuple[float, float, float, float, TurnType]:
    """Compute world ``(x, y, heading_rad, speed_cap, active_turn)`` for ``veh``."""
    seg = SEGMENTS[veh.current_seg_id]
    if veh.mission_phase == "ON_SCENE" and veh.on_scene_xy is not None:
        return (
            veh.on_scene_xy[0],
            veh.on_scene_xy[1],
            math.atan2(seg.dy, seg.dx),
            0.0,
            TurnType.STRAIGHT,
        )
    s = veh.s
    turn_zone_start = seg.length - ROAD_HALF

    if s > turn_zone_start and veh.seg_idx + 1 < len(veh.route):
        seg_out = SEGMENTS[veh.route[veh.seg_idx + 1]]
        turn = _classify_turn(seg, seg_out)
        p0, p1, p2, arc_len, is_straight = _turn_control_points(
            seg, veh.lane, seg_out, veh.next_lane
        )
        if not is_straight:
            t = max(0.0, min(1.0, (s - turn_zone_start) / arc_len))
            x, y, heading = _bezier_eval(p0, p1, p2, t)
            cap = 7.5 if turn == TurnType.RIGHT else 10.0
            return x, y, heading, cap, turn

    r_off = INNER_OFFSET if veh.lane == 0 else OUTER_OFFSET
    x = seg.x0 + s * seg.dx + r_off * seg.rx
    y = seg.y0 + s * seg.dy + r_off * seg.ry
    heading = math.atan2(seg.dy, seg.dx)

    cap = math.inf
    turn_hint = TurnType.STRAIGHT
    if veh.seg_idx + 1 < len(veh.route) and s > turn_zone_start - 14.0:
        seg_out = SEGMENTS[veh.route[veh.seg_idx + 1]]
        turn_hint = _classify_turn(seg, seg_out)
        if turn_hint != TurnType.STRAIGHT:
            base_cap = 7.5 if turn_hint == TurnType.RIGHT else 10.0
            frac = max(0.0, min(1.0, (turn_zone_start - s) / 14.0))
            cap = base_cap + 5.5 * frac

    return x, y, heading, cap, turn_hint


class JunctionNode:
    """Independent multi-algorithm signal controller + zebra crossing pedestrian phase."""

    def __init__(
        self,
        jid: str,
        signal_config: SignalConfig,
        policy: ControlPolicy,
    ) -> None:
        self.jid = jid
        self.meta = JUNCTIONS[jid]
        initial_app = Approach.NORTH if jid in ("J1", "J3", "J5") else Approach.EAST
        self.controller = TrafficSignalController(
            config=signal_config,
            policy=policy,
            initial_approach=initial_app,
            junction_id=jid,
            is_office_corridor=self.meta.is_office_corridor,
        )
        self.ped_state: str = "IDLE"
        self.ped_timer: float = 0.0
        self.ped_cooldown: float = 6.0
        self.ped_request_pending: bool = False
        self.walk_duration: float = 7.0
        self.clear_duration: float = 5.5
        self.last_metrics: Dict[Approach, ApproachMetrics] = {
            a: ApproachMetrics(approach=a) for a in CLOCKWISE_APPROACHES
        }
        self.crosswalk_occupied: Dict[Approach, bool] = {a: False for a in CLOCKWISE_APPROACHES}

    def get_signal_color(self, approach: Approach) -> SignalColor:
        if self.ped_state in ("WALK", "CLEAR"):
            return SignalColor.RED
        return self.controller.get_signal_color(approach)

    def get_ped_signal(self) -> str:
        if self.ped_state == "WALK":
            return "WALK"
        if self.ped_state == "CLEAR":
            return "CLEAR"
        return "WAIT"

    def update(
        self,
        dt: float,
        metrics: Dict[Approach, ApproachMetrics],
        waiting_peds: int,
        max_ped_wait: float,
        crossing_peds: int,
        crosswalk_occupied: Dict[Approach, bool],
        sim_hour: float = 8.5,
        sim_time: Optional[float] = None,
    ) -> None:
        self.last_metrics = metrics
        self.crosswalk_occupied = crosswalk_occupied
        self.ped_cooldown = max(0.0, self.ped_cooldown - dt)
        has_emergency = any(m.emergency_count > 0 for m in metrics.values())

        if self.ped_state == "WALK":
            self.ped_timer += dt
            if has_emergency or self.ped_timer >= self.walk_duration:
                self.ped_state = "CLEAR"
                self.ped_timer = 0.0
            self.controller.reason = f"ZEBRA WALK ({max(0.0, self.walk_duration - self.ped_timer):.1f}s)"
            return

        if self.ped_state == "CLEAR":
            self.ped_timer += dt
            if crossing_peds == 0 or self.ped_timer >= self.clear_duration:
                self.ped_state = "IDLE"
                self.ped_timer = 0.0
                self.ped_cooldown = 14.0
                self.ped_request_pending = False
                if has_emergency:
                    em_app = select_emergency_approach(metrics)
                    if em_app is not None:
                        self.controller._start_green(em_app, metrics, is_emergency=True)
                else:
                    nxt = self.controller._select_next_adaptive(metrics)
                    self.controller._start_green(nxt, metrics)
            else:
                self.controller.reason = f"ZEBRA CLEAR ({crossing_peds} crossing)"
            return

        self.controller.update(dt, metrics, sim_hour=sim_hour, sim_time=sim_time)

        auto_trigger = waiting_peds >= 2 and max_ped_wait >= 14.0
        want_ped = (self.ped_request_pending or auto_trigger) and (
            self.ped_cooldown <= 0.0 or self.ped_request_pending
        )

        if want_ped and not has_emergency:
            if (
                self.controller.phase_state == PhaseState.GREEN
                and self.controller.phase_timer
                >= min(
                    self.controller.config.g_min,
                    5.0 if self.ped_request_pending else self.controller.config.g_min,
                )
            ):
                self.controller._enter_yellow(
                    self.controller.active_approach,
                    "Yielding for Zebra Crossing",
                    emergency_fast=self.ped_request_pending,
                )
            elif (
                self.controller.phase_state == PhaseState.ALL_RED
                and self.controller.phase_timer >= self.controller._phase_all_red_dur - dt * 1.1
            ):
                self.ped_state = "WALK"
                self.ped_timer = 0.0
                self.ped_request_pending = False
                self.controller.reason = f"ZEBRA WALK ({self.walk_duration:.0f}s)"


class CorridorSimulation:
    """Expanded 6-junction Chord Rd corridor with Corporate Office, 2 Hospitals, Fire Station & Zebra Crossings."""

    def __init__(
        self,
        signal_config: Optional[SignalConfig] = None,
        policy: ControlPolicy = ControlPolicy.ADAPTIVE,
        seed: int = 42,
        auto_spawn: bool = True,
        auto_pedestrians: bool = True,
        demand_profile: str = "Morning Rush",
        sim_hour: Optional[float] = None,
        seed_initial: bool = True,
    ) -> None:
        self.signal_config = signal_config or SignalConfig()
        self.rng = random.Random(seed)
        self.auto_spawn = auto_spawn
        self.auto_pedestrians = auto_pedestrians
        self.demand_profile = demand_profile

        self.junctions: Dict[str, JunctionNode] = {
            jid: JunctionNode(jid, self.signal_config, policy)
            for jid in JUNCTION_ORDER
        }
        self.vehicles: List[NetworkVehicle] = []
        self.pedestrians: List[Pedestrian] = []
        self._next_vid: int = 1
        self._next_pid: int = 1
        self.sim_time: float = 0.0
        self.sim_hour: float = sim_hour if sim_hour is not None else 8.5

        self.entry_rates: Dict[str, float] = {}
        self._next_entry_spawn: Dict[str, float] = {}
        self._next_ped_spawn: Dict[str, float] = {}

        # Global KPIs
        self.total_cleared: int = 0
        self._cleared_wait_sum: float = 0.0
        self.max_wait_observed: float = 0.0
        self.emergency_cleared: int = 0
        self._emergency_wait_sum: float = 0.0
        self.peds_crossed: int = 0
        self.missions_completed: int = 0
        self.last_mission_event: Optional[str] = None
        self._house_rr_idx: int = 0
        self.office_arrivals: int = 0
        self.office_departures: int = 0

        self.set_demand_profile(demand_profile, seed_initial=seed_initial)
        if sim_hour is not None:
            self.set_time_of_day(sim_hour, reseed=False)

    @property
    def policy(self) -> ControlPolicy:
        return self.junctions["J1"].controller.policy

    def set_policy(self, policy: ControlPolicy) -> None:
        for jn in self.junctions.values():
            jn.controller.set_policy(policy)

    def set_time_of_day(self, hour: float, reseed: bool = False) -> None:
        """Set 24-hour clock and adjust traffic + Corporate Office peak flow."""
        self.sim_hour = float(hour) % 24.0
        period = get_time_period(self.sim_hour)
        mapping = {
            "MORNING_PEAK": "Morning Rush",
            "MIDDAY": "Midday Balanced",
            "EVENING_PEAK": "Evening Peak",
            "NIGHT": "Night Off-Peak",
        }
        self.set_demand_profile(mapping[period], seed_initial=reseed)

    def set_demand_profile(self, profile: str, seed_initial: bool = True) -> None:
        self.demand_profile = profile
        # Sync hour if preset chosen directly
        if profile == "Morning Rush" and get_time_period(self.sim_hour) != "MORNING_PEAK":
            self.sim_hour = 8.5
        elif profile == "Evening Peak" and get_time_period(self.sim_hour) != "EVENING_PEAK":
            self.sim_hour = 18.0
        elif profile == "Midday Balanced" and get_time_period(self.sim_hour) != "MIDDAY":
            self.sim_hour = 13.0
        elif profile == "Night Off-Peak" and get_time_period(self.sim_hour) != "NIGHT":
            self.sim_hour = 22.5

        profiles: Dict[str, Dict[str, float]] = {
            "Morning Rush": {
                "N0_J1": 9 / 60.0, "S0_J5": 5 / 60.0,
                "W1_J1": 4 / 60.0, "E1_J1": 5 / 60.0,
                "W2_J2": 4 / 60.0, "E2_J2": 5 / 60.0,
                "W3_J3": 7 / 60.0,
                "W4_J4": 4 / 60.0, "E4_J4": 4 / 60.0,
                "W5_J5": 5 / 60.0, "E5_J5": 5 / 60.0,
                "E6_J6": 2 / 60.0, "N6_J6": 2 / 60.0, "S6_J6": 2 / 60.0,
            },
            "Evening Peak": {
                "N0_J1": 4 / 60.0, "S0_J5": 7 / 60.0,
                "W1_J1": 3 / 60.0, "E1_J1": 3 / 60.0,
                "W2_J2": 3 / 60.0, "E2_J2": 3 / 60.0,
                "W3_J3": 4 / 60.0,
                "W4_J4": 3 / 60.0, "E4_J4": 3 / 60.0,
                "W5_J5": 4 / 60.0, "E5_J5": 4 / 60.0,
                # Corporate Office Evening Outward Peak surge
                "E6_J6": 12 / 60.0, "N6_J6": 5 / 60.0, "S6_J6": 5 / 60.0,
            },
            "Midday Balanced": {
                k: 4 / 60.0
                for k in (
                    "N0_J1", "S0_J5", "W1_J1", "E1_J1", "W2_J2", "E2_J2",
                    "W3_J3", "W4_J4", "E4_J4", "W5_J5", "E5_J5", "E6_J6", "N6_J6", "S6_J6",
                )
            },
            "Night Off-Peak": {
                k: 1.5 / 60.0
                for k in (
                    "N0_J1", "S0_J5", "W1_J1", "E1_J1", "W2_J2", "E2_J2",
                    "W3_J3", "W4_J4", "E4_J4", "W5_J5", "E5_J5", "E6_J6", "N6_J6", "S6_J6",
                )
            },
            "Heavy Arterial": {
                "N0_J1": 12 / 60.0, "S0_J5": 10 / 60.0,
                "W1_J1": 3 / 60.0, "E1_J1": 3 / 60.0,
                "W2_J2": 3 / 60.0, "E2_J2": 3 / 60.0,
                "W3_J3": 4 / 60.0,
                "W4_J4": 3 / 60.0, "E4_J4": 3 / 60.0,
                "W5_J5": 4 / 60.0, "E5_J5": 4 / 60.0,
                "E6_J6": 5 / 60.0, "N6_J6": 2 / 60.0, "S6_J6": 2 / 60.0,
            },
        }
        self.entry_rates = dict(profiles.get(profile, profiles["Morning Rush"]))
        for seg_id, rate in self.entry_rates.items():
            self._next_entry_spawn[seg_id] = self.sim_time + self.rng.expovariate(max(1e-4, rate))
        for jid, jm in JUNCTIONS.items():
            self._next_ped_spawn[jid] = self.sim_time + self.rng.expovariate(jm.ped_rate / 60.0)

        if seed_initial:
            self.vehicles.clear()
            self.pedestrians.clear()
            for seg_id, rate in self.entry_rates.items():
                n_seed = min(2, max(1, int(round(rate * 10.0))))
                seg = SEGMENTS[seg_id]
                for i in range(n_seed):
                    vt = self._sample_regular_type()
                    lane = i % 2
                    s_pos = max(12.0, seg.length - STOP_OFFSET - 3.0 - i * 11.0)
                    is_commuter = (
                        get_time_period(self.sim_hour) == "MORNING_PEAK"
                        and seg_id not in ("E6_J6", "N6_J6", "S6_J6")
                        and self.rng.random() < 0.45
                    )
                    route = None
                    if is_commuter:
                        try:
                            route = find_segment_route(seg_id, CORPORATE_OFFICE["in_seg"])
                        except ValueError:
                            is_commuter = False
                    self._spawn_on_segment(
                        seg_id,
                        vt,
                        lane=lane,
                        s_pos=s_pos,
                        route=route,
                        force=True,
                        is_office_commuter=is_commuter,
                    )
            for jid in ("J2", "J5"):
                self.spawn_pedestrians(jid, count=2, trigger_request=False)

    def _sample_regular_type(self) -> VehicleType:
        mix = normalize_modal_mix(DEFAULT_MODAL_MIX)
        types = list(mix.keys())
        return self.rng.choices(types, weights=[mix[t] for t in types], k=1)[0]

    def _build_route(
        self, start_seg_id: str, lane: int, is_emergency: bool = False
    ) -> Tuple[List[str], bool]:
        """Generate a connected route, factoring in Morning Inward & Evening Outward Office peaks."""
        period = get_time_period(self.sim_hour)
        if (
            not is_emergency
            and period == "MORNING_PEAK"
            and start_seg_id not in ("E6_J6", "N6_J6", "S6_J6")
            and self.rng.random() < 0.52
        ):
            try:
                return find_segment_route(start_seg_id, CORPORATE_OFFICE["in_seg"]), True
            except ValueError:
                pass

        if not is_emergency and period == "EVENING_PEAK" and start_seg_id in ("E6_J6", "N6_J6", "S6_J6"):
            exit_targets = ["J1_N0", "J5_S0", "J1_W1", "J2_W2", "J4_W4", "J5_W5", "J2_E2", "J4_E4"]
            target = self.rng.choice(exit_targets)
            try:
                return find_segment_route(start_seg_id, target), False
            except ValueError:
                pass

        route = [start_seg_id]
        cur_seg = SEGMENTS[start_seg_id]
        while cur_seg.to_node in JUNCTIONS and len(route) < 8:
            jid = cur_seg.to_node
            outs = OUTBOUND_SEGS[jid]
            candidates: List[str] = []
            for oid in outs:
                osec = SEGMENTS[oid]
                if abs(osec.dx + cur_seg.dx) < 0.1 and abs(osec.dy + cur_seg.dy) < 0.1:
                    continue
                turn = _classify_turn(cur_seg, osec)
                if is_emergency:
                    candidates.append(oid)
                elif lane == 0 and turn == TurnType.RIGHT:
                    continue
                elif lane == 1 and turn == TurnType.LEFT:
                    continue
                else:
                    candidates.append(oid)
            if not candidates:
                candidates = [oid for oid in outs if _classify_turn(cur_seg, SEGMENTS[oid]) != TurnType.STRAIGHT] or outs
            straight_cands = [c for c in candidates if _classify_turn(cur_seg, SEGMENTS[c]) == TurnType.STRAIGHT]
            if straight_cands and self.rng.random() < 0.70:
                nxt = straight_cands[0]
            else:
                nxt = self.rng.choice(candidates)
            route.append(nxt)
            cur_seg = SEGMENTS[nxt]
        return route, False

    def _trimmed_mission_polyline(
        self, route: List[str], start_s: float, end_s: float
    ) -> List[List[float]]:
        if not route:
            return []
        s0 = SEGMENTS[route[0]]
        pts: List[List[float]] = [
            [round(s0.x0 + start_s * s0.dx, 1), round(s0.y0 + start_s * s0.dy, 1)]
        ]
        for idx, sid in enumerate(route):
            seg = SEGMENTS[sid]
            if idx < len(route) - 1:
                pts.append([seg.x1, seg.y1])
            else:
                pts.append(
                    [round(seg.x0 + end_s * seg.dx, 1), round(seg.y0 + end_s * seg.dy, 1)]
                )
        return pts

    def _spawn_on_segment(
        self,
        seg_id: str,
        vtype: VehicleType,
        lane: Optional[int] = None,
        s_pos: Optional[float] = None,
        route: Optional[List[str]] = None,
        force: bool = True,
        facility_origin: Optional[str] = None,
        is_office_commuter: bool = False,
    ) -> Optional[NetworkVehicle]:
        spec = VEHICLE_SPECS[vtype]
        if lane is None:
            c0 = sum(1 for v in self.vehicles if v.current_seg_id == seg_id and v.lane == 0 and v.mission_phase != "ON_SCENE")
            c1 = sum(1 for v in self.vehicles if v.current_seg_id == seg_id and v.lane == 1 and v.mission_phase != "ON_SCENE")
            lane = 0 if c0 <= c1 else 1

        if route is None:
            chosen_route, commuter_flag = self._build_route(seg_id, lane, is_emergency=spec.is_emergency)
        else:
            chosen_route, commuter_flag = route, is_office_commuter

        same_lane = [
            v for v in self.vehicles
            if v.current_seg_id == seg_id and v.lane == lane and v.mission_phase != "ON_SCENE"
        ]
        tail = min(same_lane, key=lambda v: v.s) if same_lane else None

        pos = 6.0 if s_pos is None else s_pos
        if tail is not None and pos > tail.s - tail.length - spec.s0 - 1.2:
            pos = tail.s - tail.length - spec.s0 - 1.2
        if not force and pos < 4.0:
            return None
        pos = max(2.0, pos)

        for other in same_lane:
            if abs(other.s - pos) < (spec.length + other.length) * 0.5 + 1.0:
                if not force:
                    return None
                pos = max(1.0, other.s - other.length - spec.s0 - 1.2)

        v_init = 0.0 if (tail is not None and tail.is_stopped and tail.s - pos < 12.0) else spec.v_max * 0.65
        colors, accents, variants = _CORRIDOR_PALETTE[vtype]
        next_lane = lane
        if len(chosen_route) > 1:
            turn = _classify_turn(SEGMENTS[chosen_route[0]], SEGMENTS[chosen_route[1]])
            if turn == TurnType.LEFT:
                next_lane = 0
            elif turn == TurnType.RIGHT:
                next_lane = 1

        veh = NetworkVehicle(
            vid=self._next_vid,
            vtype=vtype,
            route=chosen_route,
            seg_idx=0,
            lane=lane,
            next_lane=next_lane,
            s=pos,
            v=v_init,
            a=0.0,
            variant=self.rng.choice(variants),
            color=self.rng.choice(colors),
            accent_color=self.rng.choice(accents),
            v_desired_factor=self.rng.uniform(0.92, 1.08),
            reaction_jitter=self.rng.uniform(-0.08, 0.08),
            is_stopped=(v_init < 0.1),
            triggered_to_go=False,
            reaction_remaining=0.0,
            wait_time=0.0,
            entered_time=self.sim_time,
            braking=(v_init < 0.1),
            facility_origin=facility_origin,
            is_office_commuter=commuter_flag,
        )
        self._next_vid += 1
        self.vehicles.append(veh)
        if not spec.is_emergency and seg_id in ("E6_J6", "N6_J6", "S6_J6") and get_time_period(self.sim_hour) == "EVENING_PEAK":
            self.office_departures += 1
        return veh

    def dispatch_from_facility(
        self, facility_id: str, house_id: Optional[str] = None
    ) -> Tuple[Optional[NetworkVehicle], str]:
        fid = facility_id.upper()
        if fid not in FACILITY_BY_ID:
            raise ValueError(f"Unknown facility: {facility_id}")
        fac = FACILITY_BY_ID[fid]
        vtype = VehicleType.AMBULANCE if fac["kind"] == "HOSPITAL" else VehicleType.FIRE_TRUCK

        if house_id and house_id.upper() in HOUSE_BY_ID:
            house = HOUSE_BY_ID[house_id.upper()]
        else:
            house = HOUSES[self._house_rr_idx % len(HOUSES)]
            self._house_rr_idx += 1

        out_route = find_segment_route(fac["seg_id"], house["out_seg"])
        ret_route = find_segment_route(house["ret_seg"], fac["ret_seg"])

        veh = self._spawn_on_segment(
            fac["seg_id"],
            vtype,
            lane=0,
            s_pos=fac["spawn_s"],
            route=out_route,
            force=True,
            facility_origin=fac["short"],
        )
        if veh is not None:
            veh.mission_phase = "OUTBOUND"
            veh.mission_house_id = house["id"]
            veh.mission_house_name = house["name"]
            veh.mission_facility_id = fid
            veh.mission_target_s = house["out_s"]
            veh.return_route = ret_route
            veh.return_start_s = house["ret_s"]
            veh.return_target_s = fac["ret_s"]
            veh.on_scene_xy = (house["x"], house["curb_y"])
            veh.route_points = self._trimmed_mission_polyline(
                out_route, fac["spawn_s"], house["out_s"]
            )

        msg = (
            f"{VEHICLE_SPECS[vtype].label} dispatched from {fac['short']} -> "
            f"{house['name']} (round-trip)"
        )
        self.last_mission_event = msg
        return veh, msg

    def dispatch_vehicle(
        self, junction_id: str, approach_str: str, vtype_str: str, burst: int = 1
    ) -> Tuple[int, str]:
        vtype = VehicleType(vtype_str.upper())
        spec = VEHICLE_SPECS[vtype]
        if not spec.is_emergency and len(self.vehicles) >= MAX_ACTIVE_VEHICLES + 15:
            return 0, "Traffic at max capacity — click Reload to clear vehicles."
        n = 1 if spec.is_emergency else max(1, min(MAX_MANUAL_BURST, int(burst)))
        spawned = 0
        chosen_app = Approach.NORTH
        for _ in range(n):
            if approach_str.upper() == "RANDOM":
                chosen_app = self.rng.choice(CLOCKWISE_APPROACHES)
            else:
                chosen_app = Approach(approach_str.upper())
            seg_id = INBOUND_SEG[(junction_id, chosen_app)]
            if self._spawn_on_segment(seg_id, vtype, force=True) is not None:
                spawned += 1
        target_lbl = "RANDOM" if approach_str.upper() == "RANDOM" else chosen_app.value
        return spawned, f"Dispatched {spawned}x {spec.label} -> {junction_id} ({target_lbl})"

    def spawn_pedestrians(
        self, junction_id: str, count: int = 6, trigger_request: bool = True
    ) -> int:
        targets = JUNCTION_ORDER if junction_id == "ALL" else [junction_id]
        created = 0
        for jid in targets:
            for i in range(count):
                side = CLOCKWISE_APPROACHES[i % 4]
                direction = 1 if self.rng.random() < 0.5 else -1
                ped = Pedestrian(
                    pid=self._next_pid,
                    junction_id=jid,
                    side=side,
                    direction=direction,
                    lateral_offset=self.rng.uniform(-0.9, 0.9),
                    progress=-10.2,
                    speed=self.rng.uniform(1.9, 2.4),
                    state="WAITING",
                    wait_time=0.0,
                    color=self.rng.choice(_PED_COLORS),
                    walk_phase=self.rng.uniform(0.0, math.tau),
                )
                self._next_pid += 1
                self.pedestrians.append(ped)
                created += 1
            if trigger_request:
                self.junctions[jid].ped_request_pending = True
        return created

    def _compute_junction_metrics(self, jid: str) -> Dict[Approach, ApproachMetrics]:
        metrics: Dict[Approach, ApproachMetrics] = {}
        for app in CLOCKWISE_APPROACHES:
            seg_id = INBOUND_SEG[(jid, app)]
            seg = SEGMENTS[seg_id]
            s_stop = seg.length - STOP_OFFSET
            vehs = [
                v
                for v in self.vehicles
                if v.current_seg_id == seg_id and v.s <= s_stop + 1.0 and v.mission_phase != "ON_SCENE"
            ]
            emergencies = [v for v in vehs if v.is_emergency]
            for v in self.vehicles:
                if (
                    v.is_emergency
                    and v.mission_phase != "ON_SCENE"
                    and v.seg_idx + 1 < len(v.route)
                    and v.route[v.seg_idx + 1] == seg_id
                    and v.s > SEGMENTS[v.current_seg_id].length - 40.0
                ):
                    emergencies.append(v)

            queued = [v for v in vehs if v.v < 0.5]
            approaching = [v for v in vehs if v.s >= s_stop - 35.0]
            pcu = sum(v.spec.pcu for v in vehs)
            waits = [v.wait_time for v in vehs]
            em_label = ""
            if emergencies:
                top = max(emergencies, key=lambda v: (v.spec.priority_rank, v.wait_time, v.s))
                em_label = top.spec.label

            metrics[app] = ApproachMetrics(
                approach=app,
                total_before_stop=len(vehs),
                queued_count=len(queued),
                approaching_count=len(approaching),
                pcu_demand=pcu,
                max_wait=max(waits) if waits else 0.0,
                avg_wait=(sum(waits) / len(waits)) if waits else 0.0,
                emergency_count=len(emergencies),
                emergency_max_wait=max((v.wait_time for v in emergencies), default=0.0),
                emergency_highest_priority=max((v.spec.priority_rank for v in emergencies), default=0),
                emergency_closest_s=max((v.s for v in emergencies), default=-999.0),
                emergency_type_label=em_label,
            )
        return metrics

    def _find_leader_and_gap(
        self, veh: NetworkVehicle, by_seg_lane: Dict[Tuple[str, int], List[NetworkVehicle]]
    ) -> Tuple[Optional[NetworkVehicle], float]:
        seg = SEGMENTS[veh.current_seg_id]
        lane_list = by_seg_lane.get((veh.current_seg_id, veh.lane), [])
        best: Optional[NetworkVehicle] = None
        best_gap = math.inf
        for cand in lane_list:
            if cand.vid != veh.vid and cand.s > veh.s:
                gap = cand.s - cand.length - veh.s
                if gap < best_gap:
                    best_gap = gap
                    best = cand
        if best is not None:
            return best, best_gap

        if veh.seg_idx + 1 < len(veh.route):
            nxt_seg_id = veh.route[veh.seg_idx + 1]
            nxt_list = by_seg_lane.get((nxt_seg_id, veh.next_lane), [])
            if nxt_list:
                tail = min(nxt_list, key=lambda c: c.s)
                gap = (seg.length - veh.s) + (tail.s - tail.length)
                return tail, gap
        return None, math.inf

    def step(self, dt: float) -> None:
        self.sim_time += dt
        # Subtle clock progression (120s sim = 10 min city time)
        self.sim_hour = (self.sim_hour + dt / 720.0) % 24.0

        # 1. Auto-spawn vehicles & pedestrians (respecting smooth network capacity caps)
        if self.auto_spawn:
            for seg_id, rate in self.entry_rates.items():
                while self.sim_time >= self._next_entry_spawn[seg_id]:
                    if len(self.vehicles) < MAX_ACTIVE_VEHICLES:
                        seg_count = sum(1 for v in self.vehicles if v.current_seg_id == seg_id)
                        if seg_count < MAX_SEGMENT_VEHICLES:
                            s_spawn = (
                                CORPORATE_OFFICE["out_s"]
                                if seg_id == CORPORATE_OFFICE["out_seg"]
                                else None
                            )
                            self._spawn_on_segment(
                                seg_id, self._sample_regular_type(), s_pos=s_spawn, force=False
                            )
                    self._next_entry_spawn[seg_id] = self.sim_time + self.rng.expovariate(
                        max(1e-4, rate)
                    )

        if self.auto_pedestrians:
            for jid, jm in JUNCTIONS.items():
                while self.sim_time >= self._next_ped_spawn[jid]:
                    if len(self.pedestrians) < MAX_ACTIVE_PEDS:
                        self.spawn_pedestrians(jid, count=1, trigger_request=False)
                    self._next_ped_spawn[jid] = self.sim_time + self.rng.expovariate(
                        jm.ped_rate / 60.0
                    )

        # 2. Update all 6 junction controllers + zebra pedestrian state machines
        for jid, jn in self.junctions.items():
            metrics = self._compute_junction_metrics(jid)
            j_peds = [p for p in self.pedestrians if p.junction_id == jid]
            waiting_peds = [p for p in j_peds if p.state == "WAITING"]
            crossing_peds = [p for p in j_peds if p.state == "CROSSING"]
            crosswalk_occ = {
                a: any(p.side == a for p in crossing_peds) for a in CLOCKWISE_APPROACHES
            }
            max_ped_wait = max((p.wait_time for p in waiting_peds), default=0.0)
            jn.update(
                dt,
                metrics,
                len(waiting_peds),
                max_ped_wait,
                len(crossing_peds),
                crosswalk_occ,
                sim_hour=self.sim_hour,
                sim_time=self.sim_time,
            )

        # 3. Update pedestrians
        surviving_peds: List[Pedestrian] = []
        for p in self.pedestrians:
            jn = self.junctions[p.junction_id]
            if p.state == "WAITING":
                p.wait_time += dt
                if jn.ped_state == "WALK":
                    p.state = "CROSSING"
            if p.state == "CROSSING":
                p.progress += p.speed * dt
                p.walk_phase += dt * 9.0
                if p.progress >= 10.2:
                    p.state = "DONE"
                    self.peds_crossed += 1
                    continue
            surviving_peds.append(p)
        self.pedestrians = surviving_peds

        # 4. Update vehicles (IDM + start-up wave + zebra yield + round-trip missions + Office arrivals)
        by_seg_lane: Dict[Tuple[str, int], List[NetworkVehicle]] = {}
        for v in self.vehicles:
            if v.mission_phase == "ON_SCENE":
                continue
            by_seg_lane.setdefault((v.current_seg_id, v.lane), []).append(v)

        surviving_vehs: List[NetworkVehicle] = []
        for veh in self.vehicles:
            spec = veh.spec
            if veh.mission_phase == "ON_SCENE":
                veh.v = 0.0
                veh.a = 0.0
                veh.braking = True
                veh.mission_dwell_remaining -= dt
                if veh.mission_dwell_remaining <= 0.0:
                    veh.mission_phase = "RETURNING"
                    veh.route = list(veh.return_route)
                    veh.seg_idx = 0
                    ret_seg_id = veh.route[0]
                    c0 = [v for v in self.vehicles if v.vid != veh.vid and v.mission_phase != "ON_SCENE" and v.current_seg_id == ret_seg_id and v.lane == 0]
                    c1 = [v for v in self.vehicles if v.vid != veh.vid and v.mission_phase != "ON_SCENE" and v.current_seg_id == ret_seg_id and v.lane == 1]
                    chosen_lane = 0 if len(c0) <= len(c1) else 1
                    lane_vehs = c0 if chosen_lane == 0 else c1
                    s_ret = veh.return_start_s
                    for other in sorted(lane_vehs, key=lambda o: o.s, reverse=True):
                        if abs(other.s - s_ret) < (spec.length + other.length) * 0.5 + 2.5:
                            s_ret = max(4.0, other.s - other.length - spec.s0 - 1.2)
                    veh.lane = chosen_lane
                    veh.s = s_ret
                    veh.next_lane = chosen_lane
                    if len(veh.route) > 1:
                        t_first = _classify_turn(SEGMENTS[veh.route[0]], SEGMENTS[veh.route[1]])
                        if t_first == TurnType.LEFT:
                            veh.next_lane = 0
                        elif t_first == TurnType.RIGHT:
                            veh.next_lane = 1
                    veh.mission_target_s = veh.return_target_s
                    veh.is_stopped = False
                    veh.triggered_to_go = False
                    veh.v = 2.5
                    veh.braking = False
                    veh.route_points = self._trimmed_mission_polyline(
                        veh.route, veh.s, veh.return_target_s
                    )
                    action_word = "picked up patient at" if veh.vtype == VehicleType.AMBULANCE else "completed response at"
                    self.last_mission_event = (
                        f"{spec.label} {action_word} {veh.mission_house_name} -> returning to {veh.facility_origin}"
                    )
                surviving_vehs.append(veh)
                continue

            seg = SEGMENTS[veh.current_seg_id]
            s_stop = seg.length - STOP_OFFSET
            leader, gap_veh = self._find_leader_and_gap(veh, by_seg_lane)

            dest_active = (
                veh.mission_phase in ("OUTBOUND", "RETURNING")
                and veh.seg_idx == len(veh.route) - 1
                and veh.mission_target_s is not None
            )

            sig_wall_active = False
            if (
                not dest_active
                and seg.to_node in self.junctions
                and seg.approach_at_end is not None
                and veh.s <= s_stop + 0.5
            ):
                jn = self.junctions[seg.to_node]
                sig_col = jn.get_signal_color(seg.approach_at_end)
                occ = jn.crosswalk_occupied.get(seg.approach_at_end, False)
                if occ or sig_col == SignalColor.RED:
                    sig_wall_active = True
                elif sig_col == SignalColor.YELLOW:
                    d_stop = (veh.v ** 2) / (2.0 * 4.2)
                    if (s_stop - 0.5 - veh.s) >= d_stop - 0.4:
                        sig_wall_active = True

            if veh.is_stopped and veh.s <= s_stop + 1.0:
                is_front = leader is None or gap_veh > 12.0
                if is_front:
                    if sig_wall_active:
                        veh.triggered_to_go = False
                        veh.reaction_remaining = 0.0
                        veh.v = 0.0
                        veh.a = 0.0
                        veh.braking = True
                    else:
                        if not veh.triggered_to_go:
                            veh.triggered_to_go = True
                            veh.reaction_remaining = max(0.12, spec.lead_reaction + veh.reaction_jitter)
                        veh.reaction_remaining -= dt
                        if veh.reaction_remaining <= 0.0:
                            veh.is_stopped = False
                            veh.triggered_to_go = False
                            if veh.first_move_time is None:
                                veh.first_move_time = self.sim_time
                        else:
                            veh.v = 0.0
                            veh.a = 0.0
                            veh.braking = True
                else:
                    can_go = (not leader.is_stopped) and (leader.v >= 0.65 or gap_veh >= spec.s0 + 0.70)
                    if not can_go:
                        veh.triggered_to_go = False
                        veh.reaction_remaining = 0.0
                        veh.v = 0.0
                        veh.a = 0.0
                        veh.braking = True
                    else:
                        if not veh.triggered_to_go:
                            veh.triggered_to_go = True
                            veh.reaction_remaining = max(0.15, spec.follow_reaction + veh.reaction_jitter)
                        veh.reaction_remaining -= dt
                        if veh.reaction_remaining <= 0.0:
                            veh.is_stopped = False
                            veh.triggered_to_go = False
                            if veh.first_move_time is None:
                                veh.first_move_time = self.sim_time
                        else:
                            veh.v = 0.0
                            veh.a = 0.0
                            veh.braking = True

            _, _, _, speed_cap, _ = evaluate_network_pose(veh)
            if not veh.is_stopped:
                v0 = min(spec.v_max * veh.v_desired_factor, speed_cap)
                a_free = spec.a_max * (1.0 - (veh.v / max(v0, 0.5)) ** 4)

                a_veh = a_free
                if leader is not None:
                    dv = veh.v - leader.v
                    s_star = spec.s0 + max(
                        0.0,
                        veh.v * spec.T + (veh.v * dv) / (2.0 * math.sqrt(spec.a_max * spec.b_comf)),
                    )
                    a_veh = spec.a_max * (1.0 - (s_star / max(0.25, gap_veh)) ** 2)

                a_sig = a_free
                if sig_wall_active:
                    s_star_sig = 0.7 + max(
                        0.0,
                        veh.v * 1.1 + (veh.v ** 2) / (2.0 * math.sqrt(spec.a_max * spec.b_comf)),
                    )
                    gap_sig = max(0.20, (s_stop - 0.5) - veh.s)
                    a_sig = spec.a_max * (1.0 - (s_star_sig / gap_sig) ** 2)
                elif dest_active and veh.mission_target_s is not None:
                    gap_dest = veh.mission_target_s - veh.s
                    if gap_dest < 35.0:
                        s_star_dest = 0.6 + max(
                            0.0,
                            veh.v * 1.0 + (veh.v ** 2) / (2.0 * math.sqrt(spec.a_max * spec.b_comf)),
                        )
                        a_sig = spec.a_max * (1.0 - (s_star_dest / max(0.20, gap_dest)) ** 2)

                a_cmd = max(-6.5, min(spec.a_max, a_free, a_veh, a_sig))
                v_new = max(0.0, veh.v + a_cmd * dt)
                if v_new > speed_cap + 0.5:
                    v_new = max(speed_cap, veh.v - 3.0 * dt)
                s_new = veh.s + 0.5 * (veh.v + v_new) * dt

                if leader is not None and gap_veh < 25.0:
                    max_s_lead = veh.s + gap_veh - 0.65
                    if s_new > max_s_lead:
                        s_new = max_s_lead
                        v_new = min(v_new, max(0.0, leader.v))

                if sig_wall_active and veh.s <= s_stop:
                    max_bar = s_stop - 0.35
                    if s_new > max_bar:
                        s_new = max_bar
                        v_new = 0.0
                if dest_active and veh.mission_target_s is not None and s_new > veh.mission_target_s:
                    s_new = veh.mission_target_s
                    v_new = 0.0

                veh.a = a_cmd
                veh.v = v_new
                veh.s = s_new

                if veh.v < 0.12 and (
                    (sig_wall_active and veh.s >= s_stop - 6.0)
                    or (leader is not None and leader.v < 0.3 and (gap_veh - (s_new - veh.s)) < spec.s0 + 2.5)
                ):
                    veh.is_stopped = True
                    veh.triggered_to_go = False
                    veh.v = 0.0
                    veh.a = 0.0
                veh.braking = veh.is_stopped or (veh.a < -0.45)

            if veh.v < 0.5:
                veh.wait_time += dt
                if veh.wait_time > self.max_wait_observed:
                    self.max_wait_observed = veh.wait_time

            exited = False
            arrived_house = False
            if dest_active and veh.mission_target_s is not None:
                if veh.s >= veh.mission_target_s - 2.5 and (veh.v < 1.3 or veh.s >= veh.mission_target_s - 0.5):
                    if veh.mission_phase == "OUTBOUND":
                        arrived_house = True
                        veh.mission_phase = "ON_SCENE"
                        veh.mission_dwell_remaining = 4.0 if veh.vtype == VehicleType.AMBULANCE else 4.5
                        veh.v = 0.0
                        veh.a = 0.0
                        veh.braking = True
                        status_word = "loading patient" if veh.vtype == VehicleType.AMBULANCE else "responding on scene"
                        self.last_mission_event = (
                            f"{spec.label} arrived at {veh.mission_house_name} — {status_word}..."
                        )
                    elif veh.mission_phase == "RETURNING":
                        exited = True
                        self.missions_completed += 1
                        self.last_mission_event = (
                            f"{spec.label} returned safely to {veh.facility_origin}!"
                        )
            elif veh.is_office_commuter and veh.current_seg_id == CORPORATE_OFFICE["in_seg"] and veh.s >= CORPORATE_OFFICE["in_s"]:
                exited = True
                self.office_arrivals += 1

            if not arrived_house and not exited and veh.seg_idx + 1 < len(veh.route):
                turn_zone_start = seg.length - ROAD_HALF
                seg_out = SEGMENTS[veh.route[veh.seg_idx + 1]]
                _, _, _, arc_len, is_straight = _turn_control_points(
                    seg, veh.lane, seg_out, veh.next_lane
                )
                trans_end = seg.length if is_straight else (turn_zone_start + arc_len)
                if veh.s >= trans_end:
                    overshoot = veh.s - trans_end
                    veh.seg_idx += 1
                    veh.lane = veh.next_lane
                    veh.s = (0.0 if is_straight else ROAD_HALF) + overshoot
                    if veh.seg_idx + 1 < len(veh.route):
                        nxt_turn = _classify_turn(
                            SEGMENTS[veh.current_seg_id], SEGMENTS[veh.route[veh.seg_idx + 1]]
                        )
                        if nxt_turn == TurnType.LEFT:
                            veh.next_lane = 0
                        elif nxt_turn == TurnType.RIGHT:
                            veh.next_lane = 1
                        else:
                            veh.next_lane = veh.lane
            elif not arrived_house and not exited and veh.s >= seg.length:
                exited = True

            if exited:
                self.total_cleared += 1
                self._cleared_wait_sum += veh.wait_time
                if veh.is_emergency:
                    self.emergency_cleared += 1
                    self._emergency_wait_sum += veh.wait_time
            else:
                surviving_vehs.append(veh)

        self.vehicles = surviving_vehs

    def get_snapshot(self, include_static: bool = True) -> Dict[str, Any]:
        active_waits = [v.wait_time for v in self.vehicles]
        total_samples = self.total_cleared + len(active_waits)
        avg_wait = (
            (self._cleared_wait_sum + sum(active_waits)) / total_samples
            if total_samples > 0
            else 0.0
        )
        max_wait = max(self.max_wait_observed, max(active_waits, default=0.0))
        active_em_waits = [v.wait_time for v in self.vehicles if v.is_emergency]
        em_samples = self.emergency_cleared + len(active_em_waits)
        em_avg = (
            (self._emergency_wait_sum + sum(active_em_waits)) / em_samples
            if em_samples > 0
            else 0.0
        )

        junctions_payload: Dict[str, Any] = {}
        for jid in JUNCTION_ORDER:
            jn = self.junctions[jid]
            ctrl = jn.controller
            j_peds = [p for p in self.pedestrians if p.junction_id == jid]
            queued = sum(m.queued_count for m in jn.last_metrics.values())
            pcu = sum(m.pcu_demand for m in jn.last_metrics.values())
            j_max_w = max((m.max_wait for m in jn.last_metrics.values()), default=0.0)
            junctions_payload[jid] = {
                "jid": jid,
                "name": jn.meta.name,
                "short_name": jn.meta.short_name,
                "x": jn.meta.x,
                "y": jn.meta.y,
                "is_office_corridor": jn.meta.is_office_corridor,
                "active_approach": ctrl.active_approach.value,
                "phase_state": ctrl.phase_state.value,
                "countdown": round(ctrl.get_countdown(ctrl.active_approach), 1),
                "reason": ctrl.reason,
                "emergency_active": ctrl.emergency_active,
                "emergency_approach": ctrl.emergency_approach.value if ctrl.emergency_approach else None,
                "emergency_type": ctrl.emergency_type,
                "ped_state": jn.ped_state,
                "ped_signal": jn.get_ped_signal(),
                "ped_waiting": sum(1 for p in j_peds if p.state == "WAITING"),
                "ped_crossing": sum(1 for p in j_peds if p.state == "CROSSING"),
                "queued": queued,
                "pcu": round(pcu, 1),
                "max_wait": round(j_max_w, 1),
                "signals": {
                    a.value: jn.get_signal_color(a).value for a in CLOCKWISE_APPROACHES
                },
            }

        vehicles_payload = []
        for v in self.vehicles:
            x, y, heading, _, turn_hint = evaluate_network_pose(v)
            hl = v.length * 0.5
            vehicles_payload.append(
                {
                    "vid": v.vid,
                    "vtype": v.vtype.value,
                    "variant": v.variant,
                    "color": v.color,
                    "accent": v.accent_color,
                    "cx": round(x - hl * math.cos(heading), 2),
                    "cy": round(y - hl * math.sin(heading), 2),
                    "heading": round(heading, 4),
                    "length": v.length,
                    "width": v.width,
                    "braking": v.braking,
                    "turn": turn_hint.value,
                    "is_emergency": v.is_emergency,
                    "route_points": v.route_points if v.is_emergency else [],
                    "mission_phase": v.mission_phase,
                    "mission_house_id": v.mission_house_id,
                    "mission_house_name": v.mission_house_name,
                    "mission_dwell": round(v.mission_dwell_remaining, 1),
                    "facility_origin": v.facility_origin,
                }
            )

        active_incidents = [
            {
                "house_id": v.mission_house_id,
                "kind": "MEDICAL" if v.vtype == VehicleType.AMBULANCE else "FIRE",
                "phase": v.mission_phase,
            }
            for v in self.vehicles
            if v.is_emergency and v.mission_house_id and v.mission_phase in ("OUTBOUND", "ON_SCENE")
        ]

        peds_payload = []
        for p in self.pedestrians:
            px, py = p.world_pos()
            peds_payload.append(
                {
                    "pid": p.pid,
                    "x": round(px, 2),
                    "y": round(py, 2),
                    "state": p.state,
                    "color": p.color,
                    "walk_phase": round(p.walk_phase, 2),
                }
            )

        period = get_time_period(self.sim_hour)
        payload: Dict[str, Any] = {
            "sim_time": round(self.sim_time, 2),
            "sim_hour": round(self.sim_hour, 2),
            "time_period": period,
            "policy": self.policy.value,
            "demand_profile": self.demand_profile,
            "auto_spawn": self.auto_spawn,
            "auto_pedestrians": self.auto_pedestrians,
            "bounds": {
                "g_min": self.signal_config.g_min,
                "g_max": self.signal_config.g_max,
                "w_max": self.signal_config.w_max,
                "t_fixed_green": self.signal_config.t_fixed_green,
            },
            "junctions": junctions_payload,
            "vehicles": vehicles_payload,
            "pedestrians": peds_payload,
            "active_incidents": active_incidents,
            "last_mission_event": self.last_mission_event,
            "office_stats": {
                "inward_arrivals": self.office_arrivals,
                "outward_departures": self.office_departures,
                "mode": "INWARD PEAK" if period == "MORNING_PEAK" else ("OUTWARD PEAK" if period == "EVENING_PEAK" else "NORMAL"),
            },
            "algorithms": get_algorithms_info(),
            "global": {
                "active_vehicles": len(self.vehicles),
                "total_cleared": self.total_cleared,
                "avg_wait": round(avg_wait, 1),
                "max_wait": round(max_wait, 1),
                "emergency_cleared": self.emergency_cleared,
                "emergency_avg_wait": round(em_avg, 1),
                "peds_crossed": self.peds_crossed,
                "missions_completed": self.missions_completed,
            },
        }
        if include_static:
            payload["map_static"] = {
                "bounds": [MAP_X_MIN, MAP_X_MAX, MAP_Y_MIN, MAP_Y_MAX],
                "segments": [
                    {
                        "id": s.seg_id,
                        "name": s.name,
                        "x0": s.x0,
                        "y0": s.y0,
                        "x1": s.x1,
                        "y1": s.y1,
                        "is_main": s.is_main,
                    }
                    for s in SEGMENTS.values()
                ],
                "tree_branches": TREE_BRANCHES,
                "parks": PARKS,
                "city_blocks": CITY_BLOCKS,
                "metro_corridor": METRO_CORRIDOR,
                "facilities": FACILITIES,
                "corporate_office": CORPORATE_OFFICE,
                "houses": HOUSES,
                "landmarks": LANDMARKS,
            }
        return payload


def run_corridor_comparison(
    demand_profile: str = "Morning Rush",
    signal_config: Optional[SignalConfig] = None,
    duration: float = 180.0,
    seed: int = 42,
    sim_hour: Optional[float] = None,
) -> Dict[str, Any]:
    """Run deterministic comparison (Fixed vs Algo 1..3) across all 6 junctions."""
    cfg = signal_config or SignalConfig()
    algos_info = get_algorithms_info()

    def _run(pol: ControlPolicy) -> Dict[str, Any]:
        sim = CorridorSimulation(
            signal_config=SignalConfig(
                g_min=cfg.g_min,
                g_max=cfg.g_max,
                t_yellow=cfg.t_yellow,
                t_all_red=cfg.t_all_red,
                w_max=cfg.w_max,
                t_fixed_green=cfg.t_fixed_green,
            ),
            policy=pol,
            seed=seed,
            auto_spawn=True,
            auto_pedestrians=True,
            demand_profile=demand_profile,
            sim_hour=sim_hour,
        )
        dt = 0.05
        steps = int(round(duration / dt))
        sample_steps = int(round(3.0 / dt))
        series_t: List[float] = []
        series_avg: List[float] = []
        series_max: List[float] = []
        j_wait_acc: Dict[str, List[float]] = {jid: [] for jid in JUNCTION_ORDER}

        for step_idx in range(1, steps + 1):
            if step_idx == int(35.0 / dt):
                sim.dispatch_from_facility("H1", house_id="HOUSE_1")
            elif step_idx == int(60.0 / dt):
                sim.spawn_pedestrians("J5", count=6, trigger_request=True)
            elif step_idx == int(95.0 / dt):
                sim.dispatch_from_facility("FS", house_id="HOUSE_5")
            elif step_idx == int(135.0 / dt):
                sim.dispatch_from_facility("H2", house_id="HOUSE_6")

            sim.step(dt)
            if step_idx % sample_steps == 0 or step_idx == steps:
                snap = sim.get_snapshot(include_static=False)
                series_t.append(snap["sim_time"])
                series_avg.append(snap["global"]["avg_wait"])
                series_max.append(snap["global"]["max_wait"])
                for jid in JUNCTION_ORDER:
                    j_wait_acc[jid].append(snap["junctions"][jid]["max_wait"])

        final = sim.get_snapshot(include_static=False)
        per_j_avg = {
            jid: round(sum(vals) / len(vals), 2) if vals else 0.0
            for jid, vals in j_wait_acc.items()
        }
        info = algos_info.get(pol.value, {})
        return {
            "policy": pol.value,
            "file": info.get("file", "fixed"),
            "implemented": True,
            "avg_wait": final["global"]["avg_wait"],
            "max_wait": final["global"]["max_wait"],
            "throughput": final["global"]["total_cleared"],
            "emergency_avg_wait": final["global"]["emergency_avg_wait"],
            "emergency_cleared": final["global"]["emergency_cleared"],
            "peds_crossed": final["global"]["peds_crossed"],
            "missions_completed": final["global"]["missions_completed"],
            "per_junction_avg_wait": per_j_avg,
            "series_t": series_t,
            "series_avg_wait": series_avg,
            "series_max_wait": series_max,
        }

    fixed = _run(ControlPolicy.FIXED)
    algo_1 = _run(ControlPolicy.ADAPTIVE)

    def _run_optional(pol: ControlPolicy, fname: str) -> Dict[str, Any]:
        if is_algorithm_implemented(pol):
            res = _run(pol)
            res["file"] = fname
            res["implemented"] = True
            return res
        return {
            "policy": pol.value,
            "file": fname,
            "implemented": False,
            "avg_wait": fixed["avg_wait"],
            "max_wait": fixed["max_wait"],
            "throughput": fixed["throughput"],
            "emergency_avg_wait": fixed["emergency_avg_wait"],
            "emergency_cleared": fixed["emergency_cleared"],
            "peds_crossed": fixed["peds_crossed"],
            "missions_completed": fixed["missions_completed"],
            "per_junction_avg_wait": dict(fixed["per_junction_avg_wait"]),
            "series_t": list(fixed["series_t"]),
            "series_avg_wait": list(fixed["series_avg_wait"]),
            "series_max_wait": list(fixed["series_max_wait"]),
        }

    algo_2 = _run_optional(ControlPolicy.ALGO_2, "algorithm_2_custom.py")
    algo_3 = _run_optional(ControlPolicy.ALGO_3, "algorithm_3_custom.py")

    avg_red = (
        100.0 * (fixed["avg_wait"] - algo_1["avg_wait"]) / fixed["avg_wait"]
        if fixed["avg_wait"] > 1e-6
        else 0.0
    )
    em_red = (
        100.0
        * (fixed["emergency_avg_wait"] - algo_1["emergency_avg_wait"])
        / fixed["emergency_avg_wait"]
        if fixed["emergency_avg_wait"] > 1e-6
        else 0.0
    )
    return {
        "mode": "corridor",
        "demand_profile": demand_profile,
        "duration": duration,
        "w_max": cfg.w_max,
        "avg_wait_reduction_pct": round(avg_red, 1),
        "emergency_wait_reduction_pct": round(em_red, 1),
        "fixed": fixed,
        "adaptive": algo_1,
        "algo_1": algo_1,
        "algo_2": algo_2,
        "algo_3": algo_3,
    }
