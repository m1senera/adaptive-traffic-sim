"""Algorithm 2 - Synchronized Adaptive Green Wave Signal Control Algorithm.

Implements arterial progression ("Green Wave") across the 6-junction city road
network combined with adaptive queue release, emergency preemption, and W_max caps:

- Chord Rd Main Arterial (J1 -> J2 -> J3 -> J4 -> J5):
  Junction spacing is 110 m. At 12.5 m/s progression speed (~45 km/h),
  travel time per link is 8.8 s, creating staggered progression offsets:
  - MORNING_PEAK / MIDDAY: Southbound wave J1 (0.0s) -> J2 (8.8s) -> J3 (17.6s)
    -> J4 (26.4s) -> J5 (35.2s), plus J3 -> J6 Office spur (+16.8s = 34.4s).
  - EVENING_PEAK: Reverse Outward Tech Park (J6 EAST 0.0s -> J3 EAST/SOUTH 16.8s)
    and Northbound Chord Rd wave J5 (0.0s) -> J4 (8.8s) -> J3 (16.8s) -> J2 (26.4s)
    -> J1 (35.2s) matching outward commuter discharge.
  - NIGHT: Compact 36s wave cycle with fast 1.2s gap-out.

- Safety & Anti-Starvation Guardrails:
  - Tier 1: Predefined emergency priority (Ambulance > Fire Truck, fast clearance).
  - Tier 2: Hard W_max enforcement so side streets never starve while waiting for a wave.
  - Tier 3: Coordinated Green Wave hold/pre-clear + early Gap-Out when empty.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from models import (
    CLOCKWISE_APPROACHES,
    AlgorithmContext,
    AlgorithmDecision,
    Approach,
    ApproachMetrics,
    PhaseState,
    SignalConfig,
    get_time_period,
)

ALGORITHM_NAME = "Adaptive Green Wave"

LINK_SPACING_M: float = 110.0
OFFICE_SPUR_M: float = 210.0
PROGRESSION_SPEED_MPS: float = 12.5
MAIN_STEP_OFFSET: float = LINK_SPACING_M / PROGRESSION_SPEED_MPS  # 8.8s
SPUR_OFFSET: float = OFFICE_SPUR_M / PROGRESSION_SPEED_MPS        # 16.8s

_SOUTHBOUND_CHAIN: Dict[str, int] = {"J1": 0, "J2": 1, "J3": 2, "J4": 3, "J5": 4}
_NORTHBOUND_CHAIN: Dict[str, int] = {"J5": 0, "J4": 1, "J3": 2, "J2": 3, "J1": 4}


def get_green_wave_plan(
    junction_id: str,
    time_period: str,
    metrics: Optional[Dict[Approach, ApproachMetrics]] = None,
) -> Tuple[Approach, float, float, float]:
    """Return ``(wave_approach, offset_sec, cycle_sec, band_sec)`` for a junction."""
    if time_period == "NIGHT":
        cycle, band = 36.0, 12.0
    elif time_period == "MIDDAY":
        cycle, band = 48.0, 18.0
    else:
        cycle, band = 52.0, 22.0

    if time_period == "EVENING_PEAK":
        if junction_id == "J6":
            return Approach.EAST, 0.0, cycle, band
        if junction_id == "J3":
            # Coordinate J3 with outward Corporate Office egress (EAST) or northbound J5->J4->J3 (SOUTH)
            if metrics is not None:
                east_pcu = metrics[Approach.EAST].pcu_demand
                south_pcu = metrics[Approach.SOUTH].pcu_demand
                wave_app = Approach.EAST if east_pcu >= south_pcu else Approach.SOUTH
            else:
                wave_app = Approach.EAST
            return wave_app, SPUR_OFFSET, cycle, band
        idx = _NORTHBOUND_CHAIN.get(junction_id, 0)
        return Approach.SOUTH, idx * MAIN_STEP_OFFSET, cycle, band

    if junction_id == "J6":
        return Approach.WEST, (2.0 * MAIN_STEP_OFFSET + SPUR_OFFSET), cycle, band

    idx = _SOUTHBOUND_CHAIN.get(junction_id, 0)
    return Approach.NORTH, idx * MAIN_STEP_OFFSET, cycle, band


def get_cycle_phase(sim_time: float, offset_sec: float, cycle_sec: float) -> float:
    """Compute modular position ``tau`` inside ``[0, cycle_sec)`` relative to offset."""
    return (sim_time - offset_sec) % max(1.0, cycle_sec)


def _wave_directional_boost(
    approach: Approach, time_period: str, is_office_corridor: bool
) -> float:
    """Directional weighting favoring main arterial and Office progression."""
    if time_period == "MORNING_PEAK":
        if is_office_corridor and approach in (Approach.NORTH, Approach.WEST):
            return 1.25
        if approach == Approach.NORTH:
            return 1.20
        return 1.0
    if time_period == "EVENING_PEAK":
        if is_office_corridor and approach in (Approach.EAST, Approach.SOUTH):
            return 1.25
        if approach == Approach.SOUTH:
            return 1.20
        return 1.0
    if time_period == "NIGHT":
        return 0.85
    if approach in (Approach.NORTH, Approach.WEST if is_office_corridor else Approach.SOUTH):
        return 1.10
    return 1.0


def compute_bounded_green_by_time_of_day(
    pcu_demand: float,
    max_other_wait: float,
    approach: Approach,
    time_period: str,
    config: SignalConfig,
    is_office_corridor: bool = False,
) -> float:
    """Compute bounded green duration in ``[config.g_min, config.g_max]`` with wave boost."""
    boost = _wave_directional_boost(approach, time_period, is_office_corridor)
    if time_period == "NIGHT":
        raw = config.g_min + 1.2 + (config.pcu_headway * 0.75) * (pcu_demand / 2.0)
    else:
        raw = (
            config.g_min
            + config.startup_lost_time
            + (config.pcu_headway * boost) * (pcu_demand / 2.0)
        )

    if max_other_wait > 0.0:
        transition = config.t_yellow + config.t_all_red
        budget = (config.w_max - transition) - max_other_wait
        if budget >= config.g_min:
            raw = min(raw, budget)
        else:
            raw = min(raw, max(config.g_min, min(28.0, raw * 0.85)))

    return max(config.g_min, min(config.g_max, raw))


def _clockwise_next(app: Approach) -> Approach:
    idx = CLOCKWISE_APPROACHES.index(app)
    return CLOCKWISE_APPROACHES[(idx + 1) % len(CLOCKWISE_APPROACHES)]


def select_emergency_approach(metrics: Dict[Approach, ApproachMetrics]) -> Optional[Approach]:
    """Tier 1 Emergency Priority: wait time -> Ambulance > Fire Truck -> proximity."""
    candidates = [m for m in metrics.values() if m.emergency_count > 0]
    if not candidates:
        return None
    best = max(
        candidates,
        key=lambda m: (
            round(m.emergency_max_wait, 2),
            m.emergency_highest_priority,
            m.emergency_closest_s,
        ),
    )
    return best.approach


def select_starved_approach(
    active_approach: Approach, config: SignalConfig, metrics: Dict[Approach, ApproachMetrics]
) -> Optional[Approach]:
    """Tier 2 Maximum Waiting Interval (W_max) check."""
    transition = config.t_yellow + config.t_all_red
    threshold = max(0.0, config.w_max - transition)
    starved = [
        m
        for m in metrics.values()
        if m.approach != active_approach and m.queued_count > 0 and m.max_wait >= threshold
    ]
    if not starved:
        return None
    return max(starved, key=lambda m: m.max_wait).approach


def select_next_approach(
    ctx: AlgorithmContext,
    wave_app: Approach,
    prefer_wave: bool,
) -> Approach:
    """Tier 3 next-approach selection blending Green Wave sync with PCU demand & wait."""
    time_period = get_time_period(ctx.sim_hour)
    transition = ctx.config.t_yellow + ctx.config.t_all_red
    threshold = max(0.0, ctx.config.w_max - transition)
    candidates = [
        m
        for m in ctx.metrics.values()
        if m.approach != ctx.active_approach and m.approaching_count > 0
    ]
    if not candidates:
        return _clockwise_next(ctx.active_approach)

    def score(m: ApproachMetrics) -> float:
        boost = _wave_directional_boost(m.approach, time_period, ctx.is_office_corridor)
        wait_factor = 1.0 + 0.8 * (m.max_wait / max(1.0, ctx.config.w_max))
        wave_bonus = 8.0 if (prefer_wave and m.approach == wave_app) else 0.0
        starvation_bonus = 1000.0 if m.max_wait >= threshold else 0.0
        return (m.pcu_demand * boost) * wait_factor + wave_bonus + starvation_bonus

    return max(candidates, key=score).approach


def _max_other_wait(approach: Approach, metrics: Dict[Approach, ApproachMetrics]) -> float:
    other = [om.max_wait for oa, om in metrics.items() if oa != approach and om.queued_count > 0]
    return max(other) if other else 0.0


def _wave_green_allocation(
    nxt_app: Approach,
    wave_app: Approach,
    tau: float,
    cycle: float,
    band: float,
    in_band: bool,
    pre_arrival: bool,
    ctx: AlgorithmContext,
    time_period: str,
) -> float:
    """Allocate bounded green tailored for Green Wave entry or pre-wave cross-street gap."""
    m = ctx.metrics[nxt_app]
    max_other = _max_other_wait(nxt_app, ctx.metrics)
    demand_g = compute_bounded_green_by_time_of_day(
        m.pcu_demand,
        max_other,
        nxt_app,
        time_period,
        ctx.config,
        ctx.is_office_corridor,
    )
    transition = ctx.config.t_yellow + ctx.config.t_all_red

    if nxt_app == wave_app and (in_band or pre_arrival):
        remaining_band = (band - tau) if in_band else band
        wave_target = min(ctx.config.g_max, max(demand_g, remaining_band))
        if max_other > 0.0:
            budget = (ctx.config.w_max - transition) - max_other
            if budget >= ctx.config.g_min:
                wave_target = min(wave_target, budget)
        return max(ctx.config.g_min, min(ctx.config.g_max, wave_target))

    # Non-wave approach: trim slightly if upcoming wave arrival falls within safety bounds
    time_to_wave = cycle - tau
    if time_to_wave >= ctx.config.g_min + transition and time_to_wave < demand_g + transition:
        trimmed = max(ctx.config.g_min, time_to_wave - transition)
        return max(ctx.config.g_min, min(ctx.config.g_max, trimmed))

    return demand_g


def decide_signal_phase(ctx: AlgorithmContext) -> AlgorithmDecision:
    """Main signal phase decision function (Algorithm 2 - Synchronized Green Wave)."""
    time_period = get_time_period(ctx.sim_hour)
    wave_app, offset, cycle, band = get_green_wave_plan(ctx.junction_id, time_period, ctx.metrics)
    tau = get_cycle_phase(ctx.sim_time, offset, cycle)
    transition = ctx.config.t_yellow + ctx.config.t_all_red
    in_band = 0.0 <= tau < band
    pre_arrival = (cycle - transition) <= tau < cycle
    wave_has_demand = ctx.metrics[wave_app].approaching_count > 0
    prefer_wave = (in_band or pre_arrival) and wave_has_demand

    em_app = select_emergency_approach(ctx.metrics)
    em_active = em_app is not None
    em_type = ctx.metrics[em_app].emergency_type_label if em_app else ""

    starved_app = (
        None
        if em_active
        else select_starved_approach(ctx.active_approach, ctx.config, ctx.metrics)
    )
    starv_active = starved_app is not None

    if ctx.phase_state == PhaseState.GREEN:
        # Tier 1: Emergency Priority
        if em_app is not None:
            if em_app == ctx.active_approach:
                new_alloc = min(
                    ctx.config.emergency_hold_cap,
                    max(ctx.allocated_green, ctx.phase_timer + 2.0),
                )
                if ctx.phase_timer >= ctx.config.emergency_hold_cap:
                    nxt = select_next_approach(ctx, wave_app, prefer_wave)
                    return AlgorithmDecision(
                        action="ENTER_YELLOW",
                        next_approach=nxt,
                        reason=f"Emergency Hold Cap -> {nxt.name}",
                        emergency_active=True,
                        emergency_approach=em_app,
                        emergency_type=em_type,
                    )
                return AlgorithmDecision(
                    action="UPDATE_GREEN",
                    allocated_green=new_alloc,
                    reason=f"EMERGENCY HOLD ({em_type} on {em_app.name})",
                    emergency_active=True,
                    emergency_approach=em_app,
                    emergency_type=em_type,
                )
            if ctx.phase_timer >= ctx.config.min_preempt_green:
                return AlgorithmDecision(
                    action="ENTER_YELLOW",
                    next_approach=em_app,
                    reason=f"EMERGENCY PREEMPT -> {em_app.name} ({em_type})",
                    emergency_fast=True,
                    emergency_active=True,
                    emergency_approach=em_app,
                    emergency_type=em_type,
                )
            return AlgorithmDecision(
                action="HOLD",
                reason=f"Preempt Pending -> {em_app.name} ({em_type})",
                emergency_active=True,
                emergency_approach=em_app,
                emergency_type=em_type,
            )

        # Tier 2: Maximum Waiting Interval Enforcement
        if starved_app is not None:
            active_m = ctx.metrics[ctx.active_approach]
            if active_m.approaching_count <= 1:
                min_hold = ctx.config.g_min
            elif active_m.max_wait >= ctx.config.w_max:
                min_hold = min(ctx.allocated_green, 26.0)
            else:
                min_hold = min(ctx.allocated_green, max(ctx.config.g_min, 16.0))
            if ctx.phase_timer >= min_hold:
                wait_s = ctx.metrics[starved_app].max_wait
                return AlgorithmDecision(
                    action="ENTER_YELLOW",
                    next_approach=starved_app,
                    reason=f"MAX WAIT OVERRIDE -> {starved_app.name} ({wait_s:.1f}s)",
                    starvation_active=True,
                    starvation_approach=starved_app,
                )

        # Tier 3: Coordinated Green Wave + Adaptive Demand & Gap-Out
        active_m = ctx.metrics[ctx.active_approach]
        other_waiting = any(
            m.approaching_count > 0 for app, m in ctx.metrics.items() if app != ctx.active_approach
        )
        empty_streak = ctx.empty_streak if (active_m.approaching_count == 0 and other_waiting) else 0.0
        gap_threshold = 1.2 if time_period == "NIGHT" else ctx.config.gap_out_time

        if ctx.phase_timer >= ctx.config.g_min and empty_streak >= gap_threshold:
            nxt = wave_app if (prefer_wave and wave_app != ctx.active_approach) else select_next_approach(ctx, wave_app, prefer_wave)
            return AlgorithmDecision(
                action="ENTER_YELLOW",
                next_approach=nxt,
                reason=f"[GW:{ctx.junction_id} {time_period}] Gap-Out -> {nxt.name}",
                starvation_active=starv_active,
                starvation_approach=starved_app,
            )

        # Cross-street pre-clear just before the Green Wave platoon arrives
        if (
            ctx.active_approach != wave_app
            and prefer_wave
            and ctx.phase_timer >= ctx.config.g_min
        ):
            return AlgorithmDecision(
                action="ENTER_YELLOW",
                next_approach=wave_app,
                reason=f"[GW:{ctx.junction_id}] Wave Sync -> {wave_app.name}",
                starvation_active=starv_active,
                starvation_approach=starved_app,
            )

        # Hold Green Wave band if platoon vehicles are still approaching inside the window
        if ctx.active_approach == wave_app and in_band and wave_has_demand:
            remaining_band = max(0.0, band - tau)
            target_green = min(
                ctx.config.g_max,
                max(ctx.allocated_green, ctx.phase_timer + min(remaining_band, 4.0)),
            )
            max_other = _max_other_wait(ctx.active_approach, ctx.metrics)
            if max_other > 0.0:
                budget = (ctx.config.w_max - transition) - max_other
                if budget >= ctx.config.g_min:
                    target_green = min(target_green, budget)
            if target_green > ctx.allocated_green + 0.25:
                return AlgorithmDecision(
                    action="UPDATE_GREEN",
                    allocated_green=target_green,
                    empty_streak=empty_streak,
                    reason=f"[GW:{ctx.junction_id} {time_period}] Wave Hold ({remaining_band:.0f}s left)",
                    starvation_active=starv_active,
                    starvation_approach=starved_app,
                )

        if ctx.phase_timer >= ctx.allocated_green:
            nxt = wave_app if (prefer_wave and wave_app != ctx.active_approach) else select_next_approach(ctx, wave_app, prefer_wave)
            return AlgorithmDecision(
                action="ENTER_YELLOW",
                next_approach=nxt,
                reason=f"[GW:{ctx.junction_id} {time_period}] Phase Complete -> {nxt.name}",
                starvation_active=starv_active,
                starvation_approach=starved_app,
            )

        return AlgorithmDecision(
            action="HOLD",
            empty_streak=empty_streak,
            starvation_active=starv_active,
            starvation_approach=starved_app,
        )

    if ctx.phase_state == PhaseState.YELLOW:
        nxt_app = ctx.next_approach
        reason = ""
        fast = False
        if em_app is not None and em_app != ctx.active_approach:
            nxt_app = em_app
            fast = True
            reason = f"EMERGENCY PREEMPT -> {em_app.name} ({em_type})"
        elif starved_app is not None and nxt_app != starved_app:
            nxt_app = starved_app
        if ctx.phase_timer >= ctx.phase_yellow_dur:
            return AlgorithmDecision(
                action="ENTER_ALL_RED",
                next_approach=nxt_app,
                reason=reason,
                emergency_fast=fast,
                emergency_active=em_active,
                emergency_approach=em_app,
                emergency_type=em_type,
                starvation_active=starv_active,
                starvation_approach=starved_app,
            )
        return AlgorithmDecision(
            action="HOLD",
            next_approach=nxt_app,
            reason=reason,
            emergency_fast=fast,
            emergency_active=em_active,
            emergency_approach=em_app,
            emergency_type=em_type,
            starvation_active=starv_active,
            starvation_approach=starved_app,
        )

    # ALL_RED
    wave_candidate = wave_app if (prefer_wave and wave_app != ctx.active_approach) else None
    nxt_app = (
        em_app
        or starved_app
        or wave_candidate
        or ctx.next_approach
        or select_next_approach(ctx, wave_app, prefer_wave)
    )
    if ctx.phase_timer >= ctx.phase_all_red_dur:
        alloc = _wave_green_allocation(
            nxt_app,
            wave_app,
            tau,
            cycle,
            band,
            in_band,
            pre_arrival,
            ctx,
            time_period,
        )
        m = ctx.metrics[nxt_app]
        if em_app == nxt_app:
            reason = f"EMERGENCY GREEN ({em_type} on {nxt_app.name})"
        elif starved_app is not None and nxt_app == starved_app:
            reason = f"MAX WAIT SERVED ({nxt_app.name}, W={m.max_wait:.1f}s)"
        elif nxt_app == wave_app:
            reason = f"[GW:{ctx.junction_id} {time_period}] Green Wave {alloc:.1f}s (off={offset:.1f}s)"
        else:
            reason = f"[GW:{ctx.junction_id} {time_period}] Side Green {alloc:.1f}s (PCU={m.pcu_demand:.1f})"
        return AlgorithmDecision(
            action="START_GREEN",
            next_approach=nxt_app,
            allocated_green=alloc,
            reason=reason,
            is_emergency=(em_app == nxt_app),
            emergency_active=em_active,
            emergency_approach=em_app,
            emergency_type=em_type,
            starvation_active=starv_active,
            starvation_approach=starved_app,
        )
    return AlgorithmDecision(
        action="HOLD",
        next_approach=nxt_app,
        emergency_fast=em_active,
        emergency_active=em_active,
        emergency_approach=em_app,
        emergency_type=em_type,
        starvation_active=starv_active,
        starvation_approach=starved_app,
    )
