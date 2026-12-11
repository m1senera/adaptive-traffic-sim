"""Headless comparative evaluator for Fixed vs Adaptive traffic signal policies."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from datasets import DEFAULT_MODAL_MIX, normalize_modal_mix
from geometry import S_STOP
from models import (
    CLOCKWISE_APPROACHES,
    VEHICLE_SPECS,
    Approach,
    ControlPolicy,
    ScenarioPreset,
    ScheduledArrival,
    SignalConfig,
    TurnType,
    VehicleType,
)
from simulation import TrafficSimulation


@dataclass
class PolicyRunSummary:
    """Summary metrics and time series for one policy simulation run."""

    policy: ControlPolicy
    duration: float
    avg_wait: float
    max_wait: float
    throughput: int
    emergency_cleared: int
    emergency_avg_wait: float
    w_max_violations: int
    per_approach_avg_wait: Dict[Approach, float]
    series_t: List[float]
    series_avg_wait: List[float]
    series_max_wait: List[float]
    series_queue_len: List[int]
    series_cleared: List[int]


@dataclass
class PolicyComparisonResult:
    """Side-by-side comparison of Fixed vs Adaptive policies on identical arrivals."""

    counts: Dict[Approach, int]
    duration: float
    w_max: float
    fixed: PolicyRunSummary
    adaptive: PolicyRunSummary

    @property
    def avg_wait_reduction_pct(self) -> float:
        if self.fixed.avg_wait <= 1e-6:
            return 0.0
        return 100.0 * (self.fixed.avg_wait - self.adaptive.avg_wait) / self.fixed.avg_wait

    @property
    def max_wait_reduction_pct(self) -> float:
        if self.fixed.max_wait <= 1e-6:
            return 0.0
        return 100.0 * (self.fixed.max_wait - self.adaptive.max_wait) / self.fixed.max_wait

    @property
    def emergency_wait_reduction_pct(self) -> float:
        if self.fixed.emergency_avg_wait <= 1e-6:
            return 0.0
        return (
            100.0
            * (self.fixed.emergency_avg_wait - self.adaptive.emergency_avg_wait)
            / self.fixed.emergency_avg_wait
        )

    @property
    def throughput_delta_pct(self) -> float:
        if self.fixed.throughput <= 0:
            return 0.0
        return 100.0 * (self.adaptive.throughput - self.fixed.throughput) / self.fixed.throughput


def generate_arrival_schedule(
    counts: Dict[Approach, int],
    modal_mix: Optional[Dict[VehicleType, float]],
    duration: float = 240.0,
    seed: int = 42,
    include_emergencies: bool = True,
) -> List[ScheduledArrival]:
    """Generate a deterministic, identical stream of arrivals for fair comparison."""
    rng = random.Random(seed)
    mix = normalize_modal_mix(modal_mix or DEFAULT_MODAL_MIX)
    vtypes = list(mix.keys())
    weights = [mix[t] for t in vtypes]

    schedule: List[ScheduledArrival] = []

    # Initial seeded vehicles at t = 0 proportional to demand counts
    for app in CLOCKWISE_APPROACHES:
        cnt = max(0, int(counts.get(app, 0)))
        initial_n = min(cnt, 8)
        lane_cursor = {0: S_STOP - 1.5, 1: S_STOP - 1.5}
        for i in range(initial_n):
            vt = rng.choices(vtypes, weights=weights, k=1)[0]
            spec = VEHICLE_SPECS[vt]
            lane = i % 2
            turn = (
                (TurnType.LEFT if lane == 0 else TurnType.RIGHT)
                if rng.random() < 0.16
                else TurnType.STRAIGHT
            )
            schedule.append(
                ScheduledArrival(
                    time=0.0,
                    approach=app,
                    vtype=vt,
                    lane=lane,
                    turn=turn,
                    seed_s=lane_cursor[lane],
                )
            )
            lane_cursor[lane] -= spec.length + spec.s0 + rng.uniform(1.2, 4.0)

        # Poisson arrivals over [0, duration]
        rate = cnt / 60.0
        if rate > 1e-6:
            t = rng.expovariate(rate)
            while t < duration - 8.0:
                vt = rng.choices(vtypes, weights=weights, k=1)[0]
                lane = rng.choice((0, 1))
                turn = (
                    (TurnType.LEFT if lane == 0 else TurnType.RIGHT)
                    if rng.random() < 0.16
                    else TurnType.STRAIGHT
                )
                schedule.append(
                    ScheduledArrival(
                        time=round(t, 3),
                        approach=app,
                        vtype=vt,
                        lane=lane,
                        turn=turn,
                    )
                )
                t += rng.expovariate(rate)

    if include_emergencies and duration >= 60.0:
        events = [
            (min(45.0, duration * 0.25), Approach.EAST, VehicleType.AMBULANCE),
            (min(125.0, duration * 0.55), Approach.SOUTH, VehicleType.FIRE_TRUCK),
        ]
        if duration >= 180.0:
            events.append((min(190.0, duration * 0.80), Approach.WEST, VehicleType.AMBULANCE))
        for t_ev, app_ev, vt_ev in events:
            schedule.append(
                ScheduledArrival(
                    time=t_ev,
                    approach=app_ev,
                    vtype=vt_ev,
                    lane=1,
                    turn=TurnType.STRAIGHT,
                )
            )

    schedule.sort(key=lambda a: a.time)
    return schedule


def _run_single_policy(
    policy: ControlPolicy,
    schedule: List[ScheduledArrival],
    counts: Dict[Approach, int],
    modal_mix: Dict[VehicleType, float],
    signal_config: SignalConfig,
    duration: float,
    seed: int,
    dt: float = 0.05,
    sample_interval: float = 2.0,
) -> PolicyRunSummary:
    cfg = SignalConfig(
        g_min=signal_config.g_min,
        g_max=signal_config.g_max,
        t_yellow=signal_config.t_yellow,
        t_all_red=signal_config.t_all_red,
        w_max=signal_config.w_max,
        t_fixed_green=signal_config.t_fixed_green,
        gap_out_time=signal_config.gap_out_time,
        min_preempt_green=signal_config.min_preempt_green,
        startup_lost_time=signal_config.startup_lost_time,
        pcu_headway=signal_config.pcu_headway,
        emergency_hold_cap=signal_config.emergency_hold_cap,
    )
    sim = TrafficSimulation(
        signal_config=cfg,
        policy=policy,
        seed=seed,
        auto_spawn=False,
        scheduled_arrivals=schedule,
        counts=counts,
        modal_mix=modal_mix,
    )

    series_t: List[float] = []
    series_avg_wait: List[float] = []
    series_max_wait: List[float] = []
    series_queue_len: List[int] = []
    series_cleared: List[int] = []

    steps = int(round(duration / dt))
    sample_steps = max(1, int(round(sample_interval / dt)))

    for step_idx in range(1, steps + 1):
        sim.step(dt)
        if step_idx % sample_steps == 0 or step_idx == steps:
            gm = sim.get_global_metrics()
            q_total = sum(m.queued_count for m in gm.per_approach.values())
            series_t.append(round(gm.sim_time, 2))
            series_avg_wait.append(round(gm.avg_wait, 2))
            series_max_wait.append(round(gm.max_wait, 2))
            series_queue_len.append(q_total)
            series_cleared.append(gm.total_cleared)

    final = sim.get_global_metrics()
    per_app_avg: Dict[Approach, float] = {}
    for app in CLOCKWISE_APPROACHES:
        am = final.per_approach[app]
        waiting = [
            v.wait_time
            for v in sim.vehicles
            if v.approach == app and not v.has_cleared_stop and v.s >= -5.0
        ]
        total_cnt = am.cleared_count + len(waiting)
        total_wait = am.cleared_avg_wait * am.cleared_count + sum(waiting)
        per_app_avg[app] = (total_wait / total_cnt) if total_cnt > 0 else 0.0

    return PolicyRunSummary(
        policy=policy,
        duration=duration,
        avg_wait=final.avg_wait,
        max_wait=final.max_wait,
        throughput=final.total_cleared,
        emergency_cleared=final.emergency_cleared,
        emergency_avg_wait=final.emergency_avg_wait,
        w_max_violations=final.w_max_violations,
        per_approach_avg_wait=per_app_avg,
        series_t=series_t,
        series_avg_wait=series_avg_wait,
        series_max_wait=series_max_wait,
        series_queue_len=series_queue_len,
        series_cleared=series_cleared,
    )


def run_policy_comparison(
    counts: Dict[Approach, int],
    modal_mix: Optional[Dict[VehicleType, float]] = None,
    signal_config: Optional[SignalConfig] = None,
    duration: float = 240.0,
    seed: int = 42,
    include_emergencies: bool = True,
) -> PolicyComparisonResult:
    """Compare Fixed vs Adaptive policies over an identical synthetic traffic stream."""
    cfg = signal_config or SignalConfig()
    mix = normalize_modal_mix(modal_mix or DEFAULT_MODAL_MIX)
    schedule = generate_arrival_schedule(
        counts=counts,
        modal_mix=mix,
        duration=duration,
        seed=seed,
        include_emergencies=include_emergencies,
    )
    fixed_summary = _run_single_policy(
        ControlPolicy.FIXED, schedule, counts, mix, cfg, duration, seed
    )
    adaptive_summary = _run_single_policy(
        ControlPolicy.ADAPTIVE, schedule, counts, mix, cfg, duration, seed
    )
    return PolicyComparisonResult(
        counts=dict(counts),
        duration=duration,
        w_max=cfg.w_max,
        fixed=fixed_summary,
        adaptive=adaptive_summary,
    )


def run_all_scenarios_benchmark(
    scenarios: List[ScenarioPreset],
    signal_config: Optional[SignalConfig] = None,
    duration: float = 240.0,
    seed: int = 42,
) -> List[Tuple[str, PolicyComparisonResult]]:
    """Run Fixed vs Adaptive comparison across all loaded scenarios."""
    cfg = signal_config or SignalConfig()
    results: List[Tuple[str, PolicyComparisonResult]] = []
    for idx, sc in enumerate(scenarios):
        res = run_policy_comparison(
            counts=sc.counts,
            modal_mix=sc.modal_mix,
            signal_config=cfg,
            duration=duration,
            seed=seed + idx * 17,
            include_emergencies=True,
        )
        results.append((sc.name, res))
    return results


def export_comparison_csv(result: PolicyComparisonResult, filepath: Path | str) -> Path:
    """Export time-series and summary policy comparison metrics to CSV."""
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["# Summary Comparison", f"Duration={result.duration}s", f"W_max={result.w_max}s"])
        writer.writerow(
            [
                "Policy",
                "Avg_Wait_s",
                "Max_Wait_s",
                "Throughput_veh",
                "Emergency_Cleared",
                "Emergency_Avg_Wait_s",
                "W_max_Violations",
            ]
        )
        for s in (result.fixed, result.adaptive):
            writer.writerow(
                [
                    s.policy.value,
                    f"{s.avg_wait:.2f}",
                    f"{s.max_wait:.2f}",
                    s.throughput,
                    s.emergency_cleared,
                    f"{s.emergency_avg_wait:.2f}",
                    s.w_max_violations,
                ]
            )
        writer.writerow([])
        writer.writerow(
            [
                "Time_s",
                "Fixed_Avg_Wait_s",
                "Adaptive_Avg_Wait_s",
                "Fixed_Max_Wait_s",
                "Adaptive_Max_Wait_s",
                "Fixed_Queue",
                "Adaptive_Queue",
                "Fixed_Cleared",
                "Adaptive_Cleared",
            ]
        )
        for i, t_val in enumerate(result.fixed.series_t):
            writer.writerow(
                [
                    t_val,
                    result.fixed.series_avg_wait[i],
                    result.adaptive.series_avg_wait[i],
                    result.fixed.series_max_wait[i],
                    result.adaptive.series_max_wait[i],
                    result.fixed.series_queue_len[i],
                    result.adaptive.series_queue_len[i],
                    result.fixed.series_cleared[i],
                    result.adaptive.series_cleared[i],
                ]
            )
    return out


def export_comparison_json(result: PolicyComparisonResult, filepath: Path | str) -> Path:
    """Export comparison summary and series to JSON."""
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "counts": {a.value: c for a, c in result.counts.items()},
        "duration_s": result.duration,
        "w_max_s": result.w_max,
        "avg_wait_reduction_pct": round(result.avg_wait_reduction_pct, 2),
        "max_wait_reduction_pct": round(result.max_wait_reduction_pct, 2),
        "fixed": {
            "avg_wait_s": round(result.fixed.avg_wait, 2),
            "max_wait_s": round(result.fixed.max_wait, 2),
            "throughput": result.fixed.throughput,
            "emergency_avg_wait_s": round(result.fixed.emergency_avg_wait, 2),
            "w_max_violations": result.fixed.w_max_violations,
        },
        "adaptive": {
            "avg_wait_s": round(result.adaptive.avg_wait, 2),
            "max_wait_s": round(result.adaptive.max_wait, 2),
            "throughput": result.adaptive.throughput,
            "emergency_avg_wait_s": round(result.adaptive.emergency_avg_wait, 2),
            "w_max_violations": result.adaptive.w_max_violations,
        },
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
