"""Microscopic traffic simulation engine with IDM + cascading start-up wave."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from controller import TrafficSignalController
from datasets import DEFAULT_MODAL_MIX, normalize_modal_mix
from geometry import (
    DETECTION_RANGE,
    S_BOX_END,
    S_BOX_START,
    S_STOP,
    evaluate_pose,
)
from models import (
    CLOCKWISE_APPROACHES,
    VEHICLE_SPECS,
    Approach,
    ApproachMetrics,
    ControlPolicy,
    GlobalMetrics,
    ScheduledArrival,
    SignalColor,
    SignalConfig,
    TurnType,
    Vehicle,
    VehicleType,
)

# Cap active background vehicles so a single junction stays smooth
MAX_ACTIVE_VEHICLES: int = 40

# Visual palette per vehicle type: (body_color, accent_color, variants)
_VEHICLE_PALETTE: Dict[VehicleType, Tuple[List[str], List[str], List[str]]] = {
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
    VehicleType.AMBULANCE: (
        ["#f8fafc"],
        ["#ef4444"],
        ["ambulance"],
    ),
    VehicleType.FIRE_TRUCK: (
        ["#dc2626"],
        ["#fbbf24"],
        ["fire_truck"],
    ),
}


class TrafficSimulation:
    """Four-approach microscopic traffic simulation with realistic longitudinal dynamics."""

    def __init__(
        self,
        signal_config: Optional[SignalConfig] = None,
        policy: ControlPolicy = ControlPolicy.ADAPTIVE,
        seed: int = 42,
        auto_spawn: bool = True,
        scheduled_arrivals: Optional[List[ScheduledArrival]] = None,
        counts: Optional[Dict[Approach, int]] = None,
        modal_mix: Optional[Dict[VehicleType, float]] = None,
    ) -> None:
        self.signal_config: SignalConfig = signal_config or SignalConfig()
        self.controller: TrafficSignalController = TrafficSignalController(
            config=self.signal_config, policy=policy
        )
        self.rng: random.Random = random.Random(seed)
        self.auto_spawn: bool = auto_spawn and scheduled_arrivals is None
        self.scheduled_arrivals: List[ScheduledArrival] = sorted(
            scheduled_arrivals or [], key=lambda a: a.time
        )
        self._schedule_idx: int = 0

        self.counts: Dict[Approach, int] = dict(
            counts
            or {
                Approach.NORTH: 14,
                Approach.EAST: 12,
                Approach.SOUTH: 14,
                Approach.WEST: 12,
            }
        )
        self.modal_mix: Dict[VehicleType, float] = normalize_modal_mix(
            modal_mix or DEFAULT_MODAL_MIX
        )
        self.arrival_rates: Dict[Approach, float] = {
            app: max(0.0, self.counts[app]) / 60.0 for app in CLOCKWISE_APPROACHES
        }

        self.sim_time: float = 0.0
        self.vehicles: List[Vehicle] = []
        self._next_vid: int = 1
        self._next_auto_spawn: Dict[Approach, float] = {
            app: self._draw_interarrival(app) for app in CLOCKWISE_APPROACHES
        }

        # Cumulative statistics
        self.total_spawned: int = 0
        self.total_cleared: int = 0
        self._cleared_wait_sum: float = 0.0
        self.max_wait_observed: float = 0.0
        self.emergency_cleared: int = 0
        self._emergency_wait_sum: float = 0.0
        self.w_max_violations: int = 0
        self._violated_vids: set[int] = set()
        self._cleared_by_approach: Dict[Approach, int] = {a: 0 for a in CLOCKWISE_APPROACHES}
        self._wait_sum_by_approach: Dict[Approach, float] = {a: 0.0 for a in CLOCKWISE_APPROACHES}

        self.last_approach_metrics: Dict[Approach, ApproachMetrics] = {
            a: ApproachMetrics(approach=a) for a in CLOCKWISE_APPROACHES
        }

    def _draw_interarrival(self, app: Approach) -> float:
        rate = self.arrival_rates.get(app, 0.0)
        if rate <= 1e-6:
            return math.inf
        return self.sim_time + self.rng.expovariate(rate)

    def _sample_regular_type(self) -> VehicleType:
        types = list(self.modal_mix.keys())
        weights = [self.modal_mix[t] for t in types]
        return self.rng.choices(types, weights=weights, k=1)[0]

    def _choose_lane_for_spawn(self, approach: Approach, vtype: VehicleType) -> int:
        lane_vehicles = {
            0: [v for v in self.vehicles if v.approach == approach and v.lane == 0 and v.s < S_STOP + 2.0],
            1: [v for v in self.vehicles if v.approach == approach and v.lane == 1 and v.s < S_STOP + 2.0],
        }
        if VEHICLE_SPECS[vtype].is_emergency:
            # Emergency vehicle chooses lane with shortest queue (highest tail s or fewest vehicles)
            tail0 = min((v.s for v in lane_vehicles[0]), default=S_STOP)
            tail1 = min((v.s for v in lane_vehicles[1]), default=S_STOP)
            if abs(tail0 - tail1) > 3.0:
                return 0 if tail0 > tail1 else 1
            return 0 if len(lane_vehicles[0]) <= len(lane_vehicles[1]) else 1
        if len(lane_vehicles[0]) != len(lane_vehicles[1]):
            return 0 if len(lane_vehicles[0]) < len(lane_vehicles[1]) else 1
        return self.rng.choice((0, 1))

    def _choose_turn(self, lane: int, vtype: VehicleType) -> TurnType:
        if VEHICLE_SPECS[vtype].is_emergency:
            return TurnType.STRAIGHT
        r = self.rng.random()
        if lane == 0:
            return TurnType.LEFT if r < 0.16 else TurnType.STRAIGHT
        return TurnType.RIGHT if r < 0.16 else TurnType.STRAIGHT

    def spawn_vehicle(
        self,
        approach: Approach,
        vtype: VehicleType,
        lane: Optional[int] = None,
        turn: Optional[TurnType] = None,
        force: bool = True,
        seed_s: Optional[float] = None,
    ) -> Optional[Vehicle]:
        """Spawn a vehicle cleanly on an approach without overlapping any existing vehicle."""
        spec = VEHICLE_SPECS[vtype]
        chosen_lane = lane if lane in (0, 1) else self._choose_lane_for_spawn(approach, vtype)
        chosen_turn = turn if turn is not None else self._choose_turn(chosen_lane, vtype)
        # Keep turns consistent with lanes
        if chosen_turn == TurnType.LEFT and chosen_lane != 0:
            chosen_turn = TurnType.STRAIGHT
        if chosen_turn == TurnType.RIGHT and chosen_lane != 1:
            chosen_turn = TurnType.STRAIGHT

        same_lane = [
            v for v in self.vehicles if v.approach == approach and v.lane == chosen_lane
        ]
        tail = min(same_lane, key=lambda v: v.s) if same_lane else None

        if seed_s is not None:
            s_pos = seed_s
            if tail is not None and s_pos > tail.s - tail.length - spec.s0 - 0.8:
                s_pos = tail.s - tail.length - spec.s0 - 0.8
        else:
            s_pos = 2.0
            if tail is not None:
                max_safe_s = tail.s - tail.length - spec.s0 - 1.2
                if max_safe_s < s_pos:
                    s_pos = max_safe_s

        if not force and s_pos < -65.0:
            return None

        # Initial speed matches smooth entry or stopped queue tail
        if tail is not None and (tail.s - tail.length - s_pos) < 8.0:
            v_init = min(tail.v, spec.v_max * 0.5)
            is_stopped = tail.is_stopped and (tail.s - tail.length - s_pos) < (spec.s0 + 1.8)
            if is_stopped:
                v_init = 0.0
        elif seed_s is not None:
            sig = self.controller.get_signal_color(approach)
            is_stopped = sig != SignalColor.GREEN and s_pos <= S_STOP
            v_init = 0.0 if is_stopped else spec.v_max * 0.55
        else:
            v_init = spec.v_max * 0.72
            is_stopped = False

        colors, accents, variants = _VEHICLE_PALETTE[vtype]
        body_color = self.rng.choice(colors)
        accent_color = self.rng.choice(accents)
        variant = self.rng.choice(variants)

        veh = Vehicle(
            vid=self._next_vid,
            vtype=vtype,
            approach=approach,
            lane=chosen_lane,
            turn=chosen_turn,
            variant=variant,
            color=body_color,
            accent_color=accent_color,
            s=s_pos,
            v=v_init,
            a=0.0,
            v_desired_factor=self.rng.uniform(0.92, 1.08),
            reaction_jitter=self.rng.uniform(-0.08, 0.08),
            is_stopped=is_stopped,
            triggered_to_go=False,
            reaction_remaining=0.0,
            wait_time=0.0,
            entered_time=self.sim_time,
            braking=is_stopped,
        )
        self._next_vid += 1
        self.vehicles.append(veh)
        self.total_spawned += 1
        return veh

    def apply_vehicle_counts(
        self,
        counts: Dict[Approach, int],
        modal_mix: Optional[Dict[VehicleType, float]] = None,
        seed_initial: bool = True,
    ) -> None:
        """Apply new 4-approach demand counts and optionally seed realistic approach traffic."""
        for app in CLOCKWISE_APPROACHES:
            self.counts[app] = max(0, int(counts.get(app, 0)))
            self.arrival_rates[app] = self.counts[app] / 60.0
            self._next_auto_spawn[app] = self._draw_interarrival(app)
        if modal_mix is not None:
            self.modal_mix = normalize_modal_mix(modal_mix)

        if seed_initial:
            self.vehicles.clear()
            self._violated_vids.clear()
            for app in CLOCKWISE_APPROACHES:
                initial_n = min(self.counts[app], 10)
                lane_cursor = {0: S_STOP - 1.0, 1: S_STOP - 1.0}
                for idx in range(initial_n):
                    vtype = self._sample_regular_type()
                    spec = VEHICLE_SPECS[vtype]
                    lane = idx % 2
                    gap = spec.s0 + self.rng.uniform(1.0, 4.5)
                    target_s = lane_cursor[lane]
                    veh = self.spawn_vehicle(
                        app, vtype, lane=lane, force=True, seed_s=target_s
                    )
                    if veh is not None:
                        lane_cursor[lane] = veh.s - veh.length - gap
            self.last_approach_metrics = self._compute_approach_metrics()

    def _compute_approach_metrics(self) -> Dict[Approach, ApproachMetrics]:
        metrics: Dict[Approach, ApproachMetrics] = {}
        for app in CLOCKWISE_APPROACHES:
            app_vehs = [
                v for v in self.vehicles if v.approach == app and not v.has_cleared_stop
            ]
            # Vehicles inside detection zone or upstream backlog count toward demand;
            # gap-out checks vehicles queued or within 35m of stop line.
            before_stop = [v for v in app_vehs if v.s <= S_STOP + 1.0]
            queued = [v for v in before_stop if v.v < 0.5]
            approaching = [v for v in before_stop if v.s >= S_STOP - 35.0]
            pcu = sum(v.spec.pcu for v in before_stop)
            waits = [v.wait_time for v in before_stop]
            max_w = max(waits) if waits else 0.0
            avg_w = (sum(waits) / len(waits)) if waits else 0.0

            emergencies = [v for v in app_vehs if v.is_emergency]
            em_max_w = max((v.wait_time for v in emergencies), default=0.0)
            em_prio = max((v.spec.priority_rank for v in emergencies), default=0)
            em_closest = max((v.s for v in emergencies), default=-999.0)
            em_label = ""
            if emergencies:
                top_em = max(emergencies, key=lambda v: (v.spec.priority_rank, v.wait_time, v.s))
                em_label = top_em.spec.label

            c_cnt = self._cleared_by_approach[app]
            c_avg = (self._wait_sum_by_approach[app] / c_cnt) if c_cnt > 0 else 0.0

            metrics[app] = ApproachMetrics(
                approach=app,
                total_before_stop=len(before_stop),
                queued_count=len(queued),
                approaching_count=len(approaching),
                pcu_demand=pcu,
                max_wait=max_w,
                avg_wait=avg_w,
                emergency_count=len(emergencies),
                emergency_max_wait=em_max_w,
                emergency_highest_priority=em_prio,
                emergency_closest_s=em_closest,
                emergency_type_label=em_label,
                cleared_count=c_cnt,
                cleared_avg_wait=c_avg,
            )
        return metrics

    def get_global_metrics(self) -> GlobalMetrics:
        """Return aggregated simulation-wide KPIs."""
        active_waits = [
            v.wait_time for v in self.vehicles if not v.has_cleared_stop and v.s >= -5.0
        ]
        total_samples = self.total_cleared + len(active_waits)
        avg_wait = (
            (self._cleared_wait_sum + sum(active_waits)) / total_samples
            if total_samples > 0
            else 0.0
        )
        cur_max = max(active_waits) if active_waits else 0.0
        max_wait = max(self.max_wait_observed, cur_max)
        em_avg = (
            self._emergency_wait_sum / self.emergency_cleared
            if self.emergency_cleared > 0
            else 0.0
        )
        return GlobalMetrics(
            sim_time=self.sim_time,
            active_vehicles=len(self.vehicles),
            total_spawned=self.total_spawned,
            total_cleared=self.total_cleared,
            avg_wait=avg_wait,
            max_wait=max_wait,
            emergency_cleared=self.emergency_cleared,
            emergency_avg_wait=em_avg,
            w_max_violations=self.w_max_violations,
            per_approach=self.last_approach_metrics,
        )

    def _find_blocking_leader(
        self, veh: Vehicle, lane_list: List[Vehicle], idx: int
    ) -> Optional[Vehicle]:
        """Find nearest vehicle ahead in the same lane that constrains ``veh``."""
        if idx == 0:
            return None
        for j in range(idx - 1, -1, -1):
            cand = lane_list[j]
            if veh.s < S_BOX_START + 4.0:
                if cand.s < S_BOX_START + 6.0 or cand.turn == veh.turn:
                    return cand
            else:
                if cand.turn == veh.turn:
                    return cand
        return None

    def step(self, dt: float) -> None:
        """Advance simulation state by ``dt`` seconds."""
        self.sim_time += dt

        # 1. Process scheduled arrivals (replay mode) or Poisson auto-spawner
        while (
            self._schedule_idx < len(self.scheduled_arrivals)
            and self.scheduled_arrivals[self._schedule_idx].time <= self.sim_time + 1e-9
        ):
            ev = self.scheduled_arrivals[self._schedule_idx]
            self._schedule_idx += 1
            self.spawn_vehicle(
                ev.approach,
                ev.vtype,
                lane=ev.lane,
                turn=ev.turn,
                force=True,
                seed_s=ev.seed_s,
            )

        if self.auto_spawn:
            for app in CLOCKWISE_APPROACHES:
                while self.sim_time >= self._next_auto_spawn[app]:
                    if len(self.vehicles) < MAX_ACTIVE_VEHICLES:
                        vtype = self._sample_regular_type()
                        self.spawn_vehicle(app, vtype, force=False)
                    self._next_auto_spawn[app] = self._draw_interarrival(app)

        # 2. Compute detector metrics and update signal controller
        metrics = self._compute_approach_metrics()
        self.last_approach_metrics = metrics
        self.controller.update(dt, metrics, sim_time=self.sim_time)

        # 3. Update longitudinal kinematics per (approach, lane) front-to-back
        surviving: List[Vehicle] = []
        for app in CLOCKWISE_APPROACHES:
            sig_color = self.controller.get_signal_color(app)
            for lane in (0, 1):
                lane_vehs = [
                    v for v in self.vehicles if v.approach == app and v.lane == lane
                ]
                lane_vehs.sort(key=lambda v: v.s, reverse=True)

                # Identify whether an emergency vehicle is behind each vehicle in this lane
                em_behind = False
                has_emergency_map: Dict[int, bool] = {}
                for v in reversed(lane_vehs):
                    has_emergency_map[v.vid] = em_behind and not v.has_cleared_stop
                    if v.is_emergency and not v.has_cleared_stop:
                        em_behind = True

                for idx, veh in enumerate(lane_vehs):
                    spec = veh.spec
                    leader = self._find_blocking_leader(veh, lane_vehs, idx)
                    gap_veh = (
                        (leader.s - leader.length - veh.s) if leader is not None else math.inf
                    )

                    urgency = has_emergency_map.get(veh.vid, False)
                    reaction_scale = 0.45 if urgency else 1.0
                    a_max_eff = spec.a_max * (1.15 if urgency else 1.0)

                    # Signal stop-line virtual wall check
                    sig_wall_active = False
                    if not veh.has_cleared_stop and veh.s <= S_STOP + 0.4:
                        if sig_color == SignalColor.RED:
                            sig_wall_active = True
                        elif sig_color == SignalColor.YELLOW:
                            d_stop = (veh.v ** 2) / (2.0 * 4.2)
                            dist_to_bar = (S_STOP - 0.5) - veh.s
                            if dist_to_bar >= d_stop - 0.4:
                                sig_wall_active = True

                    # --- Cascading Start-Up Reaction-Time Wave ---
                    if veh.is_stopped and veh.s <= S_STOP + 1.0:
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
                                    veh.reaction_remaining = max(
                                        0.12,
                                        (spec.lead_reaction + veh.reaction_jitter)
                                        * reaction_scale,
                                    )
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
                            can_trigger = (not leader.is_stopped) and (
                                leader.v >= 0.65 or gap_veh >= spec.s0 + 0.70
                            )
                            if not can_trigger:
                                veh.triggered_to_go = False
                                veh.reaction_remaining = 0.0
                                veh.v = 0.0
                                veh.a = 0.0
                                veh.braking = True
                            else:
                                if not veh.triggered_to_go:
                                    veh.triggered_to_go = True
                                    veh.reaction_remaining = max(
                                        0.15,
                                        (spec.follow_reaction + veh.reaction_jitter)
                                        * reaction_scale,
                                    )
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

                    # --- IDM Longitudinal Motion ---
                    _, _, _, speed_cap, s_exit, _ = evaluate_pose(
                        veh.approach, veh.lane, veh.turn, veh.s
                    )
                    if not veh.is_stopped:
                        v0 = min(spec.v_max * veh.v_desired_factor, speed_cap)
                        a_free = a_max_eff * (1.0 - (veh.v / max(v0, 0.5)) ** 4)

                        a_veh = a_free
                        if leader is not None:
                            dv = veh.v - leader.v
                            s_star = spec.s0 + max(
                                0.0,
                                veh.v * spec.T
                                + (veh.v * dv) / (2.0 * math.sqrt(a_max_eff * spec.b_comf)),
                            )
                            gap_eff = max(0.25, gap_veh)
                            a_veh = a_max_eff * (1.0 - (s_star / gap_eff) ** 2)

                        a_sig = a_free
                        if sig_wall_active:
                            s_star_sig = 0.7 + max(
                                0.0,
                                veh.v * 1.1
                                + (veh.v ** 2) / (2.0 * math.sqrt(a_max_eff * spec.b_comf)),
                            )
                            gap_sig = max(0.20, (S_STOP - 0.5) - veh.s)
                            a_sig = a_max_eff * (1.0 - (s_star_sig / gap_sig) ** 2)

                        a_cmd = max(-6.5, min(a_max_eff, a_free, a_veh, a_sig))
                        v_new = max(0.0, veh.v + a_cmd * dt)
                        if v_new > speed_cap + 0.5:
                            v_new = max(speed_cap, veh.v - 3.0 * dt)
                        s_new = veh.s + 0.5 * (veh.v + v_new) * dt

                        # Strict anti-overlap and stop-bar safety clamps
                        if leader is not None:
                            max_s_lead = leader.s - leader.length - 0.65
                            if s_new > max_s_lead:
                                s_new = max_s_lead
                                v_new = min(v_new, max(0.0, leader.v))

                        if sig_wall_active and veh.s <= S_STOP:
                            max_s_bar = S_STOP - 0.35
                            if s_new > max_s_bar:
                                s_new = max_s_bar
                                v_new = 0.0

                        veh.a = a_cmd
                        veh.v = v_new
                        veh.s = s_new

                        # Re-enter stopped state when queued at red or behind a stopped leader
                        gap_after = (
                            (leader.s - leader.length - veh.s)
                            if leader is not None
                            else math.inf
                        )
                        if veh.v < 0.12 and (
                            (sig_wall_active and veh.s >= S_STOP - 5.0)
                            or (
                                leader is not None
                                and leader.v < 0.3
                                and gap_after < spec.s0 + 2.5
                            )
                        ):
                            veh.is_stopped = True
                            veh.triggered_to_go = False
                            veh.v = 0.0
                            veh.a = 0.0

                        veh.braking = veh.is_stopped or (veh.a < -0.45)

                    # Waiting time & clearance tracking
                    if not veh.has_cleared_stop and veh.s >= -5.0:
                        if veh.v < 0.5:
                            veh.wait_time += dt
                            if veh.wait_time > self.max_wait_observed:
                                self.max_wait_observed = veh.wait_time
                            if (
                                veh.wait_time > self.signal_config.w_max + 1.5
                                and veh.vid not in self._violated_vids
                            ):
                                self._violated_vids.add(veh.vid)
                                self.w_max_violations += 1

                        if veh.s > S_STOP + 0.5:
                            veh.has_cleared_stop = True
                            veh.cleared_stop_time = self.sim_time
                            self.total_cleared += 1
                            self._cleared_wait_sum += veh.wait_time
                            self._cleared_by_approach[app] += 1
                            self._wait_sum_by_approach[app] += veh.wait_time
                            if veh.is_emergency:
                                self.emergency_cleared += 1
                                self._emergency_wait_sum += veh.wait_time

                    if veh.s < s_exit:
                        surviving.append(veh)
                    else:
                        veh.exited_time = self.sim_time

        self.vehicles = surviving
