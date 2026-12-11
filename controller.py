"""Adaptive and fixed-time 4-approach traffic signal controller across 3 algorithm files."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Tuple

import algorithm_1_best
import algorithm_2_custom
import algorithm_3_custom
from models import (
    CLOCKWISE_APPROACHES,
    AlgorithmContext,
    AlgorithmDecision,
    Approach,
    ApproachMetrics,
    ControlPolicy,
    PhaseState,
    SignalColor,
    SignalConfig,
    get_time_period,
)

ALGORITHM_SPECS: Dict[ControlPolicy, Tuple[str, str, str]] = {
    ControlPolicy.ADAPTIVE: ("algorithm_1_best", "algorithm_1_best.py", "Algo 1"),
    ControlPolicy.ALGO_2: ("algorithm_2_custom", "algorithm_2_custom.py", "Algo 2 (Custom)"),
    ControlPolicy.ALGO_3: ("algorithm_3_custom", "algorithm_3_custom.py", "Algo 3 (Custom)"),
}

_ALGO_MODULES: Dict[ControlPolicy, Any] = {
    ControlPolicy.ADAPTIVE: algorithm_1_best,
    ControlPolicy.ALGO_2: algorithm_2_custom,
    ControlPolicy.ALGO_3: algorithm_3_custom,
}
_ALGO_ERRORS: Dict[ControlPolicy, str] = {}
_ALGO_STATUS: Dict[ControlPolicy, Dict[str, Any]] = {}


def _probe_algorithm_module(pol: ControlPolicy) -> Dict[str, Any]:
    """Probe an algorithm module safely to check whether it is implemented, blank, or broken."""
    _, fname, label = ALGORITHM_SPECS[pol]
    mod = _ALGO_MODULES.get(pol)
    load_err = _ALGO_ERRORS.get(pol, "")
    if load_err or mod is None:
        err = load_err or "Module failed to load"
        return {
            "key": pol.value,
            "file": fname,
            "label": label,
            "name": label,
            "implemented": False,
            "status": f"Error: {err}",
            "error": err,
        }

    mod_name = str(getattr(mod, "ALGORITHM_NAME", label))
    fn = getattr(mod, "decide_signal_phase", None)
    if not callable(fn):
        return {
            "key": pol.value,
            "file": fname,
            "label": label,
            "name": mod_name,
            "implemented": False,
            "status": "Blank (ready to code)",
            "error": "",
        }

    cfg = SignalConfig()
    probe_metrics: Dict[Approach, ApproachMetrics] = {
        app: ApproachMetrics(approach=app) for app in CLOCKWISE_APPROACHES
    }
    probe_metrics[Approach.NORTH].queued_count = 2
    probe_metrics[Approach.NORTH].approaching_count = 2
    probe_metrics[Approach.NORTH].pcu_demand = 2.0
    probe_ctx = AlgorithmContext(
        junction_id="J1",
        sim_hour=8.5,
        is_office_corridor=False,
        active_approach=Approach.NORTH,
        phase_state=PhaseState.GREEN,
        phase_timer=10.0,
        allocated_green=12.0,
        empty_streak=0.0,
        next_approach=None,
        phase_yellow_dur=cfg.t_yellow,
        phase_all_red_dur=cfg.t_all_red,
        config=cfg,
        metrics=probe_metrics,
        sim_time=10.0,
    )
    try:
        res = fn(probe_ctx)
        if isinstance(res, AlgorithmDecision):
            implemented = True
            status = "Active"
            error = ""
        else:
            implemented = False
            status = "Blank (ready to code)"
            error = ""
    except Exception as exc:
        implemented = False
        error = str(exc)
        status = f"Error: {exc}"

    return {
        "key": pol.value,
        "file": fname,
        "label": label,
        "name": mod_name,
        "implemented": implemented,
        "status": status,
        "error": error,
    }


def _refresh_all_status() -> Dict[str, Dict[str, Any]]:
    _ALGO_STATUS.clear()
    for pol in ALGORITHM_SPECS:
        _ALGO_STATUS[pol] = _probe_algorithm_module(pol)
    return {pol.value: dict(info) for pol, info in _ALGO_STATUS.items()}


def reload_all_algorithms() -> Dict[str, Dict[str, Any]]:
    """Hot-reload all 3 algorithm files so user edits apply live."""
    for pol, (mod_name, _, _) in ALGORITHM_SPECS.items():
        try:
            existing = _ALGO_MODULES.get(pol)
            if existing is not None:
                _ALGO_MODULES[pol] = importlib.reload(existing)
            else:
                _ALGO_MODULES[pol] = importlib.import_module(mod_name)
            _ALGO_ERRORS[pol] = ""
        except Exception as exc:
            _ALGO_ERRORS[pol] = f"{type(exc).__name__}: {exc}"
    return _refresh_all_status()


reload_custom_algorithm = reload_all_algorithms


def get_algorithms_info() -> Dict[str, Dict[str, Any]]:
    """Return cached status summary for Algo 1, Algo 2, and Algo 3."""
    if not _ALGO_STATUS:
        return _refresh_all_status()
    return {pol.value: dict(info) for pol, info in _ALGO_STATUS.items()}


def is_algorithm_implemented(policy: ControlPolicy) -> bool:
    """Return True if the selected algorithm file returns decisions."""
    if policy == ControlPolicy.FIXED:
        return True
    info = get_algorithms_info().get(policy.value)
    return bool(info and info.get("implemented"))


_refresh_all_status()


class TrafficSignalController:
    """Manages signal phases, bounded greens, emergency priority, and max-wait caps."""

    def __init__(
        self,
        config: Optional[SignalConfig] = None,
        policy: ControlPolicy = ControlPolicy.ADAPTIVE,
        initial_approach: Approach = Approach.NORTH,
        junction_id: str = "J1",
        is_office_corridor: bool = False,
    ) -> None:
        self.config: SignalConfig = config or SignalConfig()
        self.policy: ControlPolicy = policy
        self.junction_id: str = junction_id
        self.is_office_corridor: bool = is_office_corridor
        self.sim_time: float = 0.0
        self.active_approach: Approach = initial_approach
        self.phase_state: PhaseState = PhaseState.GREEN
        self.phase_timer: float = 0.0
        self.allocated_green: float = (
            self.config.t_fixed_green if policy == ControlPolicy.FIXED else self.config.g_min
        )
        self.next_approach: Optional[Approach] = None
        self.empty_streak: float = 0.0
        if policy == ControlPolicy.FIXED:
            self.reason = "Fixed Cycle (20s)"
        else:
            spec = ALGORITHM_SPECS.get(policy)
            self.reason = f"{spec[2]} Ready" if spec else "Algorithm Cycle Ready"
        self.emergency_active: bool = False
        self.emergency_approach: Optional[Approach] = None
        self.emergency_type: str = ""
        self.starvation_active: bool = False
        self.starvation_approach: Optional[Approach] = None
        self._phase_yellow_dur: float = self.config.t_yellow
        self._phase_all_red_dur: float = self.config.t_all_red
        self.green_history: List[Tuple[Approach, float, str]] = [
            (self.active_approach, self.allocated_green, self.reason)
        ]

    def set_policy(self, policy: ControlPolicy) -> None:
        """Switch between Fixed and any of the 3 Algorithm files cleanly."""
        if policy == self.policy:
            return
        self.policy = policy
        self.emergency_active = False
        self.emergency_approach = None
        self.starvation_active = False
        self.starvation_approach = None
        if policy == ControlPolicy.FIXED:
            self.allocated_green = self.config.t_fixed_green
            self.reason = f"Fixed Cycle ({self.config.t_fixed_green:.0f}s)"
        else:
            self.allocated_green = max(
                self.config.g_min, min(self.config.g_max, self.allocated_green)
            )
            _, fname, label = ALGORITHM_SPECS.get(policy, ("", "algorithm", "Algorithm"))
            if is_algorithm_implemented(policy):
                self.reason = f"Switched to {label} ({fname})"
            else:
                self.reason = f"{label} ({fname} Blank — Fixed fallback)"

    def get_signal_color(self, approach: Approach) -> SignalColor:
        """Return currently displayed signal color for an approach."""
        if approach != self.active_approach:
            return SignalColor.RED
        if self.phase_state == PhaseState.GREEN:
            return SignalColor.GREEN
        if self.phase_state == PhaseState.YELLOW:
            return SignalColor.YELLOW
        return SignalColor.RED

    def get_countdown(self, approach: Approach) -> float:
        """Return remaining seconds in the current phase for the active approach."""
        if approach != self.active_approach:
            return 0.0
        if self.phase_state == PhaseState.GREEN:
            return max(0.0, self.allocated_green - self.phase_timer)
        if self.phase_state == PhaseState.YELLOW:
            return max(0.0, self._phase_yellow_dur - self.phase_timer)
        return max(0.0, self._phase_all_red_dur - self.phase_timer)

    def compute_bounded_green(self, pcu_demand: float, max_other_wait: float) -> float:
        """Compute adaptive green duration strictly bounded to [g_min, g_max]."""
        raw = (
            self.config.g_min
            + self.config.startup_lost_time
            + self.config.pcu_headway * (pcu_demand / 2.0)
        )
        if max_other_wait > 0.0:
            transition = self.config.t_yellow + self.config.t_all_red
            budget = (self.config.w_max - transition) - max_other_wait
            if budget >= self.config.g_min:
                raw = min(raw, budget)
            else:
                raw = min(raw, max(self.config.g_min, min(28.0, raw * 0.85)))
        return max(self.config.g_min, min(self.config.g_max, raw))

    def _clockwise_next(self, app: Approach) -> Approach:
        idx = CLOCKWISE_APPROACHES.index(app)
        return CLOCKWISE_APPROACHES[(idx + 1) % len(CLOCKWISE_APPROACHES)]

    def _select_emergency_approach(
        self, metrics: Dict[Approach, ApproachMetrics]
    ) -> Optional[Approach]:
        return algorithm_1_best.select_emergency_approach(metrics)

    def _select_next_adaptive(self, metrics: Dict[Approach, ApproachMetrics]) -> Approach:
        transition = self.config.t_yellow + self.config.t_all_red
        threshold = max(0.0, self.config.w_max - transition)
        candidates = [
            m
            for m in metrics.values()
            if m.approach != self.active_approach and m.approaching_count > 0
        ]
        if not candidates:
            return self._clockwise_next(self.active_approach)

        def score(m: ApproachMetrics) -> float:
            wait_factor = 1.0 + 0.8 * (m.max_wait / max(1.0, self.config.w_max))
            starvation_bonus = 1000.0 if m.max_wait >= threshold else 0.0
            return m.pcu_demand * wait_factor + starvation_bonus

        return max(candidates, key=score).approach

    def _enter_yellow(
        self, next_app: Approach, reason: str, emergency_fast: bool = False
    ) -> None:
        self.phase_state = PhaseState.YELLOW
        self.phase_timer = 0.0
        self.empty_streak = 0.0
        self.next_approach = next_app
        self.reason = reason
        if emergency_fast:
            self._phase_yellow_dur = min(self.config.t_yellow, 2.5)
            self._phase_all_red_dur = min(self.config.t_all_red, 1.2)
        else:
            self._phase_yellow_dur = self.config.t_yellow
            self._phase_all_red_dur = self.config.t_all_red

    def _start_green(
        self,
        approach: Approach,
        metrics: Dict[Approach, ApproachMetrics],
        is_emergency: bool = False,
        reason_override: Optional[str] = None,
    ) -> None:
        self.active_approach = approach
        self.phase_state = PhaseState.GREEN
        self.phase_timer = 0.0
        self.empty_streak = 0.0
        self.next_approach = None

        if reason_override is not None or self.policy == ControlPolicy.FIXED:
            self.allocated_green = self.config.t_fixed_green
            self.reason = reason_override or f"Fixed Cycle ({self.config.t_fixed_green:.0f}s)"
        else:
            m = metrics[approach]
            other_waits = [
                om.max_wait
                for oa, om in metrics.items()
                if oa != approach and om.queued_count > 0
            ]
            max_other_wait = max(other_waits) if other_waits else 0.0
            self.allocated_green = self.compute_bounded_green(m.pcu_demand, max_other_wait)
            self.reason = (
                f"Adaptive Green {self.allocated_green:.1f}s "
                f"(PCU={m.pcu_demand:.1f}, Q={m.queued_count})"
            )
        self.green_history.append((self.active_approach, self.allocated_green, self.reason))

    def _step_fixed_cycle(
        self, metrics: Dict[Approach, ApproachMetrics], reason_prefix: str = "Fixed Cycle"
    ) -> None:
        self.emergency_active = False
        self.emergency_approach = None
        self.starvation_active = False
        self.starvation_approach = None
        fixed_reason = f"{reason_prefix} ({self.config.t_fixed_green:.0f}s)"
        if self.phase_state == PhaseState.GREEN:
            self.reason = fixed_reason
            if self.phase_timer >= self.config.t_fixed_green:
                self._enter_yellow(
                    self._clockwise_next(self.active_approach),
                    f"{reason_prefix} -> {self._clockwise_next(self.active_approach).name}",
                )
        elif self.phase_state == PhaseState.YELLOW:
            if self.phase_timer >= self._phase_yellow_dur:
                self.phase_state = PhaseState.ALL_RED
                self.phase_timer = 0.0
        elif self.phase_state == PhaseState.ALL_RED:
            if self.phase_timer >= self._phase_all_red_dur:
                nxt = self.next_approach or self._clockwise_next(self.active_approach)
                self._start_green(nxt, metrics, reason_override=fixed_reason)

    def update(
        self,
        dt: float,
        metrics: Dict[Approach, ApproachMetrics],
        sim_hour: float = 8.5,
        sim_time: Optional[float] = None,
    ) -> None:
        """Advance signal phase timer and evaluate Fixed / Algorithm 1..3 transitions."""
        self.phase_timer += dt
        if self.phase_state == PhaseState.GREEN:
            self.empty_streak += dt
        if sim_time is not None:
            self.sim_time = sim_time
        else:
            self.sim_time += dt

        if self.policy == ControlPolicy.FIXED:
            self._step_fixed_cycle(metrics)
            return

        _, fname, _ = ALGORITHM_SPECS.get(self.policy, ("", "algorithm", "Algorithm"))
        if _ALGO_ERRORS.get(self.policy):
            self._step_fixed_cycle(metrics, reason_prefix=f"{fname} [Syntax Error fallback]")
            return

        mod = _ALGO_MODULES.get(self.policy)
        if mod is None:
            self._step_fixed_cycle(metrics, reason_prefix=f"{fname} [Missing fallback]")
            return

        # On the first simulation step, align initial green with algorithm's bounded green helper if implemented
        if (
            self.phase_state == PhaseState.GREEN
            and len(self.green_history) == 1
            and self.phase_timer <= dt * 1.5
        ):
            m0 = metrics[self.active_approach]
            other0 = [
                om.max_wait
                for oa, om in metrics.items()
                if oa != self.active_approach and om.queued_count > 0
            ]
            green_fn = getattr(mod, "compute_bounded_green_by_time_of_day", None)
            if callable(green_fn):
                try:
                    period = get_time_period(sim_hour)
                    g_val = green_fn(
                        m0.pcu_demand,
                        max(other0, default=0.0),
                        self.active_approach,
                        period,
                        self.config,
                        self.is_office_corridor,
                    )
                    if isinstance(g_val, (int, float)):
                        self.allocated_green = max(
                            self.config.g_min, min(self.config.g_max, float(g_val))
                        )
                        self.reason = (
                            f"Adaptive Green {self.allocated_green:.1f}s "
                            f"(PCU={m0.pcu_demand:.1f}, Q={m0.queued_count})"
                        )
                except Exception:
                    pass

        ctx = AlgorithmContext(
            junction_id=self.junction_id,
            sim_hour=sim_hour,
            is_office_corridor=self.is_office_corridor,
            active_approach=self.active_approach,
            phase_state=self.phase_state,
            phase_timer=self.phase_timer,
            allocated_green=self.allocated_green,
            empty_streak=self.empty_streak,
            next_approach=self.next_approach,
            phase_yellow_dur=self._phase_yellow_dur,
            phase_all_red_dur=self._phase_all_red_dur,
            config=self.config,
            metrics=metrics,
            sim_time=self.sim_time,
        )

        decide_fn = getattr(mod, "decide_signal_phase", None)
        decision: Optional[AlgorithmDecision] = None
        if callable(decide_fn):
            try:
                raw = decide_fn(ctx)
                if isinstance(raw, AlgorithmDecision):
                    decision = raw
            except Exception as exc:
                self._step_fixed_cycle(metrics, reason_prefix=f"{fname} [Error: {exc}]")
                return

        if decision is None:
            self._step_fixed_cycle(metrics, reason_prefix=f"{fname} [Blank fallback]")
            return

        self._apply_decision(decision, metrics)

    def _apply_decision(
        self, d: AlgorithmDecision, metrics: Dict[Approach, ApproachMetrics]
    ) -> None:
        self.emergency_active = d.emergency_active
        self.emergency_approach = d.emergency_approach
        self.emergency_type = d.emergency_type
        self.starvation_active = d.starvation_active
        self.starvation_approach = d.starvation_approach

        if d.action == "UPDATE_GREEN":
            if d.allocated_green is not None:
                self.allocated_green = d.allocated_green
            if d.reason:
                self.reason = d.reason
        elif d.action == "ENTER_YELLOW":
            nxt = d.next_approach or self._select_next_adaptive(metrics)
            self._enter_yellow(nxt, d.reason or f"Phase Complete -> {nxt.name}", emergency_fast=d.emergency_fast)
        elif d.action == "ENTER_ALL_RED":
            if d.next_approach is not None:
                self.next_approach = d.next_approach
            if d.emergency_fast:
                self._phase_yellow_dur = min(self._phase_yellow_dur, 2.5)
                self._phase_all_red_dur = min(self._phase_all_red_dur, 1.2)
            if d.reason:
                self.reason = d.reason
            self.phase_state = PhaseState.ALL_RED
            self.phase_timer = 0.0
        elif d.action == "START_GREEN":
            nxt = d.next_approach or self._select_next_adaptive(metrics)
            self.active_approach = nxt
            self.phase_state = PhaseState.GREEN
            self.phase_timer = 0.0
            self.empty_streak = 0.0
            self.next_approach = None
            if d.allocated_green is not None:
                self.allocated_green = max(self.config.g_min, min(self.config.g_max, d.allocated_green))
            else:
                self.allocated_green = self.config.g_min
            self.reason = d.reason or f"Green {self.allocated_green:.1f}s"
            self.green_history.append((self.active_approach, self.allocated_green, self.reason))
        else:
            self.empty_streak = d.empty_streak
            if d.next_approach is not None:
                self.next_approach = d.next_approach
            if d.emergency_fast:
                self._phase_yellow_dur = min(self._phase_yellow_dur, 2.5)
                self._phase_all_red_dur = min(self._phase_all_red_dur, 1.2)
            if d.reason:
                self.reason = d.reason
