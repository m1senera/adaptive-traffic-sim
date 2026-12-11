"""Data models, vehicle physical specifications, and telemetry structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Approach(Enum):
    """Four cardinal approaches ordered clockwise."""

    NORTH = "NORTH"
    EAST = "EAST"
    SOUTH = "SOUTH"
    WEST = "WEST"


CLOCKWISE_APPROACHES: List[Approach] = [
    Approach.NORTH,
    Approach.EAST,
    Approach.SOUTH,
    Approach.WEST,
]


class VehicleType(Enum):
    """Supported traffic participant classes."""

    CAR = "CAR"
    SCOOTER = "SCOOTER"
    BIKE = "BIKE"
    HEAVY = "HEAVY"
    AMBULANCE = "AMBULANCE"
    FIRE_TRUCK = "FIRE_TRUCK"


REGULAR_VEHICLE_TYPES: List[VehicleType] = [
    VehicleType.CAR,
    VehicleType.SCOOTER,
    VehicleType.BIKE,
    VehicleType.HEAVY,
]

EMERGENCY_VEHICLE_TYPES: List[VehicleType] = [
    VehicleType.AMBULANCE,
    VehicleType.FIRE_TRUCK,
]


class SignalColor(Enum):
    """Displayed traffic signal lens color."""

    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


class PhaseState(Enum):
    """Internal signal controller phase machine state."""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ALL_RED = "ALL_RED"


class ControlPolicy(Enum):
    """Traffic signal scheduling strategy."""

    FIXED = "FIXED"
    ADAPTIVE = "ADAPTIVE"
    ALGO_1 = "ADAPTIVE"  # Alias -> algorithm_1_best.py
    ALGO_2 = "ALGO_2"    # algorithm_2_custom.py
    ALGO_3 = "ALGO_3"    # algorithm_3_custom.py


def parse_policy(value: str) -> ControlPolicy:
    """Parse policy strings including aliases like ALGO_1 / ADAPTIVE."""
    key = value.strip().upper()
    if key in ControlPolicy.__members__:
        return ControlPolicy[key]
    return ControlPolicy(key)


class TurnType(Enum):
    """Vehicle movement through the intersection."""

    STRAIGHT = "STRAIGHT"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


@dataclass(frozen=True)
class VehicleSpec:
    """Physical and behavioral parameters for a vehicle class (SI units)."""

    vtype: VehicleType
    label: str
    length: float
    width: float
    v_max: float
    a_max: float
    b_comf: float
    s0: float
    T: float
    pcu: float
    lead_reaction: float
    follow_reaction: float
    is_emergency: bool
    priority_rank: int


VEHICLE_SPECS: Dict[VehicleType, VehicleSpec] = {
    VehicleType.BIKE: VehicleSpec(
        vtype=VehicleType.BIKE,
        label="Bike",
        length=2.3,
        width=0.95,
        v_max=14.5,
        a_max=3.4,
        b_comf=3.5,
        s0=1.4,
        T=1.0,
        pcu=0.5,
        lead_reaction=0.35,
        follow_reaction=0.45,
        is_emergency=False,
        priority_rank=0,
    ),
    VehicleType.SCOOTER: VehicleSpec(
        vtype=VehicleType.SCOOTER,
        label="Scooter",
        length=2.1,
        width=0.95,
        v_max=12.0,
        a_max=2.7,
        b_comf=3.2,
        s0=1.4,
        T=1.1,
        pcu=0.5,
        lead_reaction=0.40,
        follow_reaction=0.50,
        is_emergency=False,
        priority_rank=0,
    ),
    VehicleType.CAR: VehicleSpec(
        vtype=VehicleType.CAR,
        label="Car",
        length=4.4,
        width=1.90,
        v_max=14.0,
        a_max=2.2,
        b_comf=3.0,
        s0=2.0,
        T=1.3,
        pcu=1.0,
        lead_reaction=0.55,
        follow_reaction=0.65,
        is_emergency=False,
        priority_rank=0,
    ),
    VehicleType.HEAVY: VehicleSpec(
        vtype=VehicleType.HEAVY,
        label="Heavy Vehicle",
        length=8.6,
        width=2.40,
        v_max=10.5,
        a_max=1.1,
        b_comf=2.2,
        s0=2.6,
        T=1.6,
        pcu=2.5,
        lead_reaction=0.85,
        follow_reaction=0.95,
        is_emergency=False,
        priority_rank=0,
    ),
    VehicleType.AMBULANCE: VehicleSpec(
        vtype=VehicleType.AMBULANCE,
        label="Ambulance",
        length=5.8,
        width=2.15,
        v_max=17.5,
        a_max=2.8,
        b_comf=3.8,
        s0=2.0,
        T=1.1,
        pcu=1.5,
        lead_reaction=0.25,
        follow_reaction=0.30,
        is_emergency=True,
        priority_rank=2,
    ),
    VehicleType.FIRE_TRUCK: VehicleSpec(
        vtype=VehicleType.FIRE_TRUCK,
        label="Fire Truck",
        length=8.4,
        width=2.40,
        v_max=15.5,
        a_max=1.8,
        b_comf=3.0,
        s0=2.4,
        T=1.3,
        pcu=2.5,
        lead_reaction=0.30,
        follow_reaction=0.35,
        is_emergency=True,
        priority_rank=1,
    ),
}


@dataclass
class SignalConfig:
    """Bounded timing and priority configuration for signal control."""

    g_min: float = 8.0
    g_max: float = 35.0
    t_yellow: float = 3.0
    t_all_red: float = 1.5
    w_max: float = 45.0
    t_fixed_green: float = 20.0
    gap_out_time: float = 2.0
    min_preempt_green: float = 2.0
    startup_lost_time: float = 2.5
    pcu_headway: float = 2.2
    emergency_hold_cap: float = 55.0


@dataclass
class Vehicle:
    """State of a simulated vehicle on an approach lane."""

    vid: int
    vtype: VehicleType
    approach: Approach
    lane: int
    turn: TurnType
    variant: str
    color: str
    accent_color: str
    s: float
    v: float
    a: float
    v_desired_factor: float
    reaction_jitter: float
    is_stopped: bool
    triggered_to_go: bool
    reaction_remaining: float
    wait_time: float
    entered_time: float
    cleared_stop_time: Optional[float] = None
    exited_time: Optional[float] = None
    braking: bool = False
    first_move_time: Optional[float] = None
    has_cleared_stop: bool = False

    @property
    def spec(self) -> VehicleSpec:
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


@dataclass
class ScenarioPreset:
    """Named four-approach synthetic demand scenario."""

    name: str
    description: str
    counts: Dict[Approach, int]
    modal_mix: Dict[VehicleType, float]
    time_of_day: str = "08:00"


@dataclass
class ScheduledArrival:
    """Deterministic arrival event used for reproducible policy comparisons."""

    time: float
    approach: Approach
    vtype: VehicleType
    lane: Optional[int] = None
    turn: Optional[TurnType] = None
    seed_s: Optional[float] = None


@dataclass
class ApproachMetrics:
    """Instantaneous detector and queue telemetry for one approach."""

    approach: Approach
    total_before_stop: int = 0
    queued_count: int = 0
    approaching_count: int = 0
    pcu_demand: float = 0.0
    max_wait: float = 0.0
    avg_wait: float = 0.0
    emergency_count: int = 0
    emergency_max_wait: float = 0.0
    emergency_highest_priority: int = 0
    emergency_closest_s: float = -999.0
    emergency_type_label: str = ""
    cleared_count: int = 0
    cleared_avg_wait: float = 0.0


@dataclass
class GlobalMetrics:
    """Aggregated simulation-wide performance telemetry."""

    sim_time: float = 0.0
    active_vehicles: int = 0
    total_spawned: int = 0
    total_cleared: int = 0
    avg_wait: float = 0.0
    max_wait: float = 0.0
    emergency_cleared: int = 0
    emergency_avg_wait: float = 0.0
    w_max_violations: int = 0
    per_approach: Dict[Approach, ApproachMetrics] = field(default_factory=dict)


def get_time_period(sim_hour: float) -> str:
    """Map 24-hour clock ``sim_hour`` into one of 4 traffic time-of-day periods."""
    h = sim_hour % 24.0
    if 7.0 <= h < 10.5:
        return "MORNING_PEAK"
    if 10.5 <= h < 16.5:
        return "MIDDAY"
    if 16.5 <= h < 20.5:
        return "EVENING_PEAK"
    return "NIGHT"


@dataclass
class AlgorithmContext:
    """Snapshot passed to the signal decision algorithm on each step."""

    junction_id: str
    sim_hour: float
    is_office_corridor: bool
    active_approach: Approach
    phase_state: PhaseState
    phase_timer: float
    allocated_green: float
    empty_streak: float
    next_approach: Optional[Approach]
    phase_yellow_dur: float
    phase_all_red_dur: float
    config: SignalConfig
    metrics: Dict[Approach, ApproachMetrics]
    sim_time: float = 0.0


@dataclass
class AlgorithmDecision:
    """Action returned by an algorithm file to update the signal state machine."""

    action: str  # "HOLD" | "ENTER_YELLOW" | "ENTER_ALL_RED" | "START_GREEN" | "UPDATE_GREEN"
    next_approach: Optional[Approach] = None
    allocated_green: Optional[float] = None
    empty_streak: float = 0.0
    reason: str = ""
    emergency_fast: bool = False
    is_emergency: bool = False
    emergency_active: bool = False
    emergency_approach: Optional[Approach] = None
    emergency_type: str = ""
    starvation_active: bool = False
    starvation_approach: Optional[Approach] = None
