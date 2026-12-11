"""Algorithm 1 - Best Adaptive Time-of-Day Traffic Signal Control Algorithm.

This is the full reference implementation ("Algo 1 (Best)"). It supports:
- Time-of-day directional priority (Morning Peak inward & Evening Peak outward Corporate Office waves)
- Demand-weighted bounded green durations strictly in [config.g_min, config.g_max]
- Predefined emergency vehicle preemption (Ambulance & Fire Truck round-trips)
- Hard maximum waiting interval enforcement (W_max anti-starvation)
- Fast gap-out when lanes clear early

Edit any of the 3 algorithm files and click "Reload .py" in the browser UI to apply live!
"""

from __future__ import annotations

from typing import Dict, Optional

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

ALGORITHM_NAME = "Time-of-Day Adaptive"


def _directional_boost(approach: Approach, time_period: str, is_office_corridor: bool) -> float:
    """Directional priority weight by time of day and Corporate Office proximity."""
    if time_period == "MORNING_PEAK":
        if is_office_corridor and approach in (Approach.WEST, Approach.NORTH):
            return 1.22  # Inward commuter wave heading toward Tech Park
        if approach in (Approach.NORTH, Approach.EAST):
            return 1.12
        return 1.0
    if time_period == "EVENING_PEAK":
        if is_office_corridor and approach in (Approach.EAST, Approach.NORTH, Approach.SOUTH):
            return 1.24  # Outward commuter wave leaving Tech Park
        if approach in (Approach.SOUTH, Approach.WEST):
            return 1.12
        return 1.0
    if time_period == "NIGHT":
        return 0.85
    return 1.0


def compute_bounded_green_by_time_of_day(
    pcu_demand: float,
    max_other_wait: float,
    approach: Approach,
    time_period: str,
    config: SignalConfig,
    is_office_corridor: bool = False,
) -> float:
    """Compute green duration strictly bounded to ``[config.g_min, config.g_max]``."""
    boost = _directional_boost(approach, time_period, is_office_corridor)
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
    """Tier 1 Predefined Emergency Priority: wait time -> Ambulance > Fire Truck -> proximity."""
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


def select_next_approach(ctx: AlgorithmContext) -> Approach:
    """Tier 3 Next-approach selection weighted by PCU demand, time-of-day, and wait urgency."""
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
        boost = _directional_boost(m.approach, time_period, ctx.is_office_corridor)
        wait_factor = 1.0 + 0.8 * (m.max_wait / max(1.0, ctx.config.w_max))
        starvation_bonus = 1000.0 if m.max_wait >= threshold else 0.0
        return (m.pcu_demand * boost) * wait_factor + starvation_bonus

    return max(candidates, key=score).approach


def decide_signal_phase(ctx: AlgorithmContext) -> AlgorithmDecision:
    """Main signal phase decision function (Algorithm 1 - Best)."""
    time_period = get_time_period(ctx.sim_hour)
    em_app = select_emergency_approach(ctx.metrics)
    em_active = em_app is not None
    em_type = ctx.metrics[em_app].emergency_type_label if em_app else ""

    starved_app = None if em_active else select_starved_approach(ctx.active_approach, ctx.config, ctx.metrics)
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
                    nxt = select_next_approach(ctx)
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

        # Tier 3: Time-of-Day Adaptive Demand & Gap-Out
        active_m = ctx.metrics[ctx.active_approach]
        other_waiting = any(
            m.approaching_count > 0 for app, m in ctx.metrics.items() if app != ctx.active_approach
        )
        empty_streak = ctx.empty_streak if (active_m.approaching_count == 0 and other_waiting) else 0.0
        gap_threshold = 1.2 if time_period == "NIGHT" else ctx.config.gap_out_time

        if ctx.phase_timer >= ctx.allocated_green:
            nxt = select_next_approach(ctx)
            return AlgorithmDecision(
                action="ENTER_YELLOW",
                next_approach=nxt,
                reason=f"[Algo1:{time_period}] Phase Complete -> {nxt.name}",
                starvation_active=starv_active,
                starvation_approach=starved_app,
            )
        if ctx.phase_timer >= ctx.config.g_min and empty_streak >= gap_threshold:
            nxt = select_next_approach(ctx)
            return AlgorithmDecision(
                action="ENTER_YELLOW",
                next_approach=nxt,
                reason=f"[Algo1:{time_period}] Gap-Out -> {nxt.name}",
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
    nxt_app = em_app or starved_app or ctx.next_approach or select_next_approach(ctx)
    if ctx.phase_timer >= ctx.phase_all_red_dur:
        m = ctx.metrics[nxt_app]
        other_waits = [
            om.max_wait for oa, om in ctx.metrics.items() if oa != nxt_app and om.queued_count > 0
        ]
        max_other_wait = max(other_waits) if other_waits else 0.0
        alloc = compute_bounded_green_by_time_of_day(
            m.pcu_demand,
            max_other_wait,
            nxt_app,
            time_period,
            ctx.config,
            ctx.is_office_corridor,
        )
        if em_app == nxt_app:
            reason = f"EMERGENCY GREEN ({em_type} on {nxt_app.name})"
        elif starved_app is not None and nxt_app == starved_app:
            reason = f"MAX WAIT SERVED ({nxt_app.name}, W={m.max_wait:.1f}s)"
        else:
            reason = f"[Algo1:{time_period}] Green {alloc:.1f}s (PCU={m.pcu_demand:.1f})"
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
