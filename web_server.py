"""Zero-dependency local HTTP server and thread-safe simulation service."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from comparison import (
    PolicyComparisonResult,
    run_all_scenarios_benchmark,
    run_policy_comparison,
)
from controller import get_algorithms_info, reload_all_algorithms
from corridor_sim import CorridorSimulation, run_corridor_comparison
from datasets import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODAL_MIX,
    load_scenarios_from_csv,
    normalize_modal_mix,
)
from geometry import evaluate_pose
from models import (
    CLOCKWISE_APPROACHES,
    VEHICLE_SPECS,
    Approach,
    ControlPolicy,
    ScenarioPreset,
    SignalConfig,
    VehicleType,
    parse_policy,
)
from simulation import TrafficSimulation

WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"


def _parse_scenarios_from_csv_text(csv_text: str) -> List[ScenarioPreset]:
    """Parse scenario rows from uploaded CSV text matching datasets.py columns."""
    handle = io.StringIO(csv_text.strip())
    reader = csv.DictReader(handle)
    if not reader.fieldnames:
        raise ValueError("Uploaded CSV has no header row.")

    scenarios: List[ScenarioPreset] = []
    for idx, raw_row in enumerate(reader, start=1):
        row = {
            k.strip().lower(): (v.strip() if v is not None else "")
            for k, v in raw_row.items()
            if k
        }
        if not any(row.values()):
            continue

        def _get_int(keys: tuple[str, ...]) -> int:
            for k in keys:
                if k in row and row[k] != "":
                    return max(0, int(float(row[k])))
            return -1

        def _get_float(keys: tuple[str, ...], default: float) -> float:
            for k in keys:
                if k in row and row[k] != "":
                    return max(0.0, float(row[k]))
            return default

        counts = {
            Approach.NORTH: _get_int(("north", "north_count", "n")),
            Approach.EAST: _get_int(("east", "east_count", "e")),
            Approach.SOUTH: _get_int(("south", "south_count", "s")),
            Approach.WEST: _get_int(("west", "west_count", "w")),
        }
        if any(c < 0 for c in counts.values()):
            missing = [a.name.lower() for a, c in counts.items() if c < 0]
            raise ValueError(f"Row {idx} missing approach counts: {', '.join(missing)}")

        name = row.get("scenario") or row.get("name") or f"CSV Row {idx}"
        time_of_day = row.get("time_of_day") or row.get("time") or "08:00"
        desc = row.get("description") or (
            f"Uploaded counts (N={counts[Approach.NORTH]}, E={counts[Approach.EAST]}, "
            f"S={counts[Approach.SOUTH]}, W={counts[Approach.WEST]})"
        )
        mix = normalize_modal_mix(
            {
                VehicleType.CAR: _get_float(("car_share", "car"), DEFAULT_MODAL_MIX[VehicleType.CAR]),
                VehicleType.SCOOTER: _get_float(
                    ("scooter_share", "scooter"), DEFAULT_MODAL_MIX[VehicleType.SCOOTER]
                ),
                VehicleType.BIKE: _get_float(("bike_share", "bike"), DEFAULT_MODAL_MIX[VehicleType.BIKE]),
                VehicleType.HEAVY: _get_float(
                    ("heavy_share", "heavy"), DEFAULT_MODAL_MIX[VehicleType.HEAVY]
                ),
            }
        )
        scenarios.append(
            ScenarioPreset(
                name=name,
                description=desc,
                counts=counts,
                modal_mix=mix,
                time_of_day=time_of_day,
            )
        )

    if not scenarios:
        raise ValueError("Uploaded CSV contains no valid rows.")
    return scenarios


def _comparison_to_dict(res: PolicyComparisonResult) -> Dict[str, Any]:
    """Serialize a PolicyComparisonResult into JSON-friendly dict."""

    def _run_dict(summary) -> Dict[str, Any]:
        return {
            "policy": summary.policy.value,
            "avg_wait": round(summary.avg_wait, 2),
            "max_wait": round(summary.max_wait, 2),
            "throughput": summary.throughput,
            "emergency_cleared": summary.emergency_cleared,
            "emergency_avg_wait": round(summary.emergency_avg_wait, 2),
            "w_max_violations": summary.w_max_violations,
            "per_approach_avg_wait": {
                a.value: round(summary.per_approach_avg_wait[a], 2) for a in CLOCKWISE_APPROACHES
            },
            "series_t": summary.series_t,
            "series_avg_wait": summary.series_avg_wait,
            "series_max_wait": summary.series_max_wait,
            "series_queue_len": summary.series_queue_len,
            "series_cleared": summary.series_cleared,
        }

    return {
        "counts": {a.value: res.counts[a] for a in CLOCKWISE_APPROACHES},
        "duration": res.duration,
        "w_max": res.w_max,
        "avg_wait_reduction_pct": round(res.avg_wait_reduction_pct, 1),
        "max_wait_reduction_pct": round(res.max_wait_reduction_pct, 1),
        "emergency_wait_reduction_pct": round(res.emergency_wait_reduction_pct, 1),
        "throughput_delta_pct": round(res.throughput_delta_pct, 1),
        "fixed": _run_dict(res.fixed),
        "adaptive": _run_dict(res.adaptive),
    }


class WebSimService:
    """Thread-safe controller wrapping TrafficSimulation for the web frontend."""

    def __init__(self, initial_scenario: Optional[str] = None) -> None:
        self.lock = threading.Lock()
        self.scenarios: List[ScenarioPreset] = load_scenarios_from_csv(DEFAULT_DATASET_PATH)
        selected = self.scenarios[0]
        if initial_scenario:
            for sc in self.scenarios:
                if initial_scenario.lower() in sc.name.lower():
                    selected = sc
                    break

        self.scenario_name: str = selected.name
        self.signal_config: SignalConfig = SignalConfig()
        self.sim: TrafficSimulation = TrafficSimulation(
            signal_config=self.signal_config,
            policy=ControlPolicy.ADAPTIVE,
            seed=42,
            auto_spawn=True,
            counts=selected.counts,
            modal_mix=selected.modal_mix,
        )
        self.sim.apply_vehicle_counts(selected.counts, selected.modal_mix, seed_initial=True)

        self.paused: bool = False
        self.speed_mult: float = 1.0
        self.phys_dt: float = 0.05
        self._accum: float = 0.0
        self.mode: str = "corridor"
        self.last_toast: str = "Ready to dispatch vehicles to any approach."
        self.last_comparison: Optional[PolicyComparisonResult] = None
        self.corridor: CorridorSimulation = CorridorSimulation(
            signal_config=SignalConfig(),
            policy=ControlPolicy.ADAPTIVE,
            seed=42,
            auto_spawn=True,
            auto_pedestrians=True,
            demand_profile="Morning Rush",
        )
        self.corridor_toast: str = "6-Junction City Arterial active (Corporate Office, 2 Hospitals, 1 Fire Station)."
        self.last_corridor_comparison: Optional[Dict[str, Any]] = None

        self._stop_event = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None

    def start_loop(self) -> None:
        """Start background simulation stepper thread."""
        if self._loop_thread is not None and self._loop_thread.is_alive():
            return
        self._stop_event.clear()
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._loop_thread.start()

    def stop_loop(self) -> None:
        """Stop background simulation stepper thread cleanly."""
        self._stop_event.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=1.5)
            self._loop_thread = None

    def _run_loop(self) -> None:
        last_wall = time.perf_counter()
        while not self._stop_event.is_set():
            now = time.perf_counter()
            real_dt = now - last_wall
            last_wall = now
            with self.lock:
                if not self.paused:
                    self._accum += min(real_dt, 0.1) * self.speed_mult
                    steps = 0
                    while self._accum >= self.phys_dt and steps < 8:
                        if self.mode == "corridor":
                            self.corridor.step(self.phys_dt)
                        else:
                            self.sim.step(self.phys_dt)
                        self._accum -= self.phys_dt
                        steps += 1
            time.sleep(0.025)

    def get_state(self) -> Dict[str, Any]:
        """Return complete JSON-serializable snapshot of simulation state."""
        with self.lock:
            sim = self.sim
            ctrl = sim.controller
            gm = sim.get_global_metrics()

            vehicles_payload: List[Dict[str, Any]] = []
            for v in sim.vehicles:
                x, y, heading, _, _, _ = evaluate_pose(v.approach, v.lane, v.turn, v.s)
                hl = v.length * 0.5
                cx = x - hl * math.cos(heading)
                cy = y - hl * math.sin(heading)
                vehicles_payload.append(
                    {
                        "vid": v.vid,
                        "vtype": v.vtype.value,
                        "variant": v.variant,
                        "color": v.color,
                        "accent": v.accent_color,
                        "cx": round(cx, 3),
                        "cy": round(cy, 3),
                        "heading": round(heading, 4),
                        "length": v.length,
                        "width": v.width,
                        "v": round(v.v, 2),
                        "braking": v.braking,
                        "turn": v.turn.value,
                        "is_emergency": v.is_emergency,
                    }
                )

            signals_payload = {
                app.value: {
                    "color": ctrl.get_signal_color(app).value,
                    "countdown": round(ctrl.get_countdown(app), 1),
                }
                for app in CLOCKWISE_APPROACHES
            }

            approaches_payload = {}
            for app in CLOCKWISE_APPROACHES:
                m = gm.per_approach[app]
                approaches_payload[app.value] = {
                    "queued": m.queued_count,
                    "approaching": m.approaching_count,
                    "pcu": round(m.pcu_demand, 1),
                    "max_wait": round(m.max_wait, 1),
                    "emergency_count": m.emergency_count,
                    "emergency_type": m.emergency_type_label,
                    "cleared": m.cleared_count,
                }

            return {
                "sim_time": round(sim.sim_time, 2),
                "paused": self.paused,
                "speed_mult": self.speed_mult,
                "auto_spawn": sim.auto_spawn,
                "toast": self.last_toast,
                "policy": ctrl.policy.value,
                "active_approach": ctrl.active_approach.value,
                "phase_state": ctrl.phase_state.value,
                "countdown": round(ctrl.get_countdown(ctrl.active_approach), 1),
                "allocated_green": round(ctrl.allocated_green, 1),
                "reason": ctrl.reason,
                "emergency_active": ctrl.emergency_active,
                "emergency_approach": ctrl.emergency_approach.value if ctrl.emergency_approach else None,
                "emergency_type": ctrl.emergency_type,
                "starvation_active": ctrl.starvation_active,
                "starvation_approach": ctrl.starvation_approach.value if ctrl.starvation_approach else None,
                "bounds": {
                    "g_min": self.signal_config.g_min,
                    "g_max": self.signal_config.g_max,
                    "w_max": self.signal_config.w_max,
                    "t_fixed_green": self.signal_config.t_fixed_green,
                },
                "counts": {a.value: sim.counts[a] for a in CLOCKWISE_APPROACHES},
                "scenario_name": self.scenario_name,
                "scenarios": [
                    {
                        "name": sc.name,
                        "description": sc.description,
                        "counts": {a.value: sc.counts[a] for a in CLOCKWISE_APPROACHES},
                    }
                    for sc in self.scenarios
                ],
                "signals": signals_payload,
                "approaches": approaches_payload,
                "global": {
                    "active_vehicles": gm.active_vehicles,
                    "total_cleared": gm.total_cleared,
                    "avg_wait": round(gm.avg_wait, 1),
                    "max_wait": round(gm.max_wait, 1),
                    "emergency_cleared": gm.emergency_cleared,
                    "emergency_avg_wait": round(gm.emergency_avg_wait, 1),
                    "w_max_violations": gm.w_max_violations,
                },
                "vehicles": vehicles_payload,
                "algorithms": get_algorithms_info(),
            }

    def dispatch(self, approach_str: str, vtype_str: str, burst: int = 1) -> Dict[str, Any]:
        """Dispatch one or burst vehicles from the web side panel."""
        vtype = VehicleType(vtype_str.upper())
        spec = VEHICLE_SPECS[vtype]
        n = 1 if spec.is_emergency else max(1, min(3, int(burst)))

        with self.lock:
            lanes_used: List[int] = []
            chosen_app = Approach.NORTH
            for _ in range(n):
                if approach_str.upper() == "RANDOM":
                    chosen_app = random.choice(CLOCKWISE_APPROACHES)
                else:
                    chosen_app = Approach(approach_str.upper())
                veh = self.sim.spawn_vehicle(chosen_app, vtype, force=True)
                if veh is not None:
                    lanes_used.append(veh.lane + 1)

            self.sim.last_approach_metrics = self.sim._compute_approach_metrics()
            if spec.is_emergency:
                lane_txt = f"Lane {lanes_used[0]}" if lanes_used else ""
                prio = (
                    "Priority Triggered"
                    if self.sim.controller.policy != ControlPolicy.FIXED
                    else "In Queue (Fixed Policy)"
                )
                self.last_toast = f"Dispatched {spec.label} -> {chosen_app.value} ({lane_txt}) — {prio}"
            else:
                target_lbl = "RANDOM" if approach_str.upper() == "RANDOM" else chosen_app.value
                self.last_toast = f"Dispatched {n}x {spec.label} -> {target_lbl}"
            return {"ok": True, "toast": self.last_toast, "spawned": len(lanes_used)}

    def set_policy(self, policy_str: str) -> Dict[str, Any]:
        pol = parse_policy(policy_str)
        with self.lock:
            self.sim.controller.set_policy(pol)
            self.last_toast = f"Switched signal controller to {pol.value} policy"
            return {"ok": True, "policy": pol.value, "toast": self.last_toast}

    def set_playback(
        self,
        paused: Optional[bool] = None,
        speed_mult: Optional[float] = None,
        auto_spawn: Optional[bool] = None,
        reset: bool = False,
        stop: bool = False,
        reload: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            if paused is not None:
                self.paused = bool(paused)
                self.last_toast = "Simulation stopped." if self.paused else "Simulation resumed."
            if speed_mult is not None:
                self.speed_mult = max(0.25, min(8.0, float(speed_mult)))
            if auto_spawn is not None:
                self.sim.auto_spawn = bool(auto_spawn)
            if stop:
                self.paused = True
                self._accum = 0.0
                self.last_toast = "Simulation stopped. Click Start to resume or Reload to clear."
            if reload or reset:
                pol = self.sim.controller.policy
                counts = dict(self.sim.counts)
                mix = dict(self.sim.modal_mix)
                auto_flag = self.sim.auto_spawn
                self.sim = TrafficSimulation(
                    signal_config=self.signal_config,
                    policy=pol,
                    seed=42,
                    auto_spawn=auto_flag,
                    counts=counts,
                    modal_mix=mix,
                )
                seed_flag = False if reload else True
                self.sim.apply_vehicle_counts(counts, mix, seed_initial=seed_flag)
                self._accum = 0.0
                if reload:
                    self.paused = False
                    self.last_toast = "Reloaded — all vehicles cleared (0 active)."
                else:
                    self.last_toast = "Simulation reset to initial demand."
            return {
                "ok": True,
                "paused": self.paused,
                "speed_mult": self.speed_mult,
                "auto_spawn": self.sim.auto_spawn,
                "toast": self.last_toast,
            }

    def set_bounds(
        self, g_min: float, g_max: float, w_max: float, t_fixed_green: float
    ) -> Dict[str, Any]:
        g_min_v = max(4.0, float(g_min))
        g_max_v = max(g_min_v + 2.0, float(g_max))
        w_max_v = max(g_min_v + 8.0, float(w_max))
        fixed_v = max(5.0, float(t_fixed_green))
        with self.lock:
            self.signal_config.g_min = g_min_v
            self.signal_config.g_max = g_max_v
            self.signal_config.w_max = w_max_v
            self.signal_config.t_fixed_green = fixed_v
            self.last_toast = f"Updated bounds: Green=[{g_min_v:.0f}s,{g_max_v:.0f}s], W_max={w_max_v:.0f}s"
            return {"ok": True, "toast": self.last_toast}

    def apply_counts(
        self, counts_dict: Dict[str, Any], scenario_name: Optional[str] = None
    ) -> Dict[str, Any]:
        parsed = {
            app: max(0, int(counts_dict.get(app.value, counts_dict.get(app.value.lower(), 0))))
            for app in CLOCKWISE_APPROACHES
        }
        with self.lock:
            mix = dict(self.sim.modal_mix)
            if scenario_name:
                self.scenario_name = scenario_name
                for sc in self.scenarios:
                    if sc.name == scenario_name:
                        mix = dict(sc.modal_mix)
                        break
            self.sim.apply_vehicle_counts(parsed, mix, seed_initial=True)
            self.last_toast = (
                f"Applied counts: N={parsed[Approach.NORTH]}, E={parsed[Approach.EAST]}, "
                f"S={parsed[Approach.SOUTH]}, W={parsed[Approach.WEST]}"
            )
            return {"ok": True, "toast": self.last_toast}

    def select_scenario(self, name: str) -> Dict[str, Any]:
        with self.lock:
            for sc in self.scenarios:
                if sc.name == name:
                    self.scenario_name = sc.name
                    self.sim.apply_vehicle_counts(sc.counts, sc.modal_mix, seed_initial=True)
                    self.last_toast = f"Loaded scenario: {sc.name}"
                    return {"ok": True, "toast": self.last_toast}
        raise ValueError(f"Scenario not found: {name}")

    def upload_csv_text(self, csv_text: str) -> Dict[str, Any]:
        loaded = _parse_scenarios_from_csv_text(csv_text)
        with self.lock:
            self.scenarios = loaded
            first = loaded[0]
            self.scenario_name = first.name
            self.sim.apply_vehicle_counts(first.counts, first.modal_mix, seed_initial=True)
            self.last_toast = f"Imported {len(loaded)} row(s) from CSV ({first.name})"
            return {"ok": True, "count": len(loaded), "toast": self.last_toast}

    def run_compare(self, duration: float = 240.0) -> Dict[str, Any]:
        with self.lock:
            counts = dict(self.sim.counts)
            mix = dict(self.sim.modal_mix)
            cfg = SignalConfig(
                g_min=self.signal_config.g_min,
                g_max=self.signal_config.g_max,
                t_yellow=self.signal_config.t_yellow,
                t_all_red=self.signal_config.t_all_red,
                w_max=self.signal_config.w_max,
                t_fixed_green=self.signal_config.t_fixed_green,
            )
        # Run headless comparison outside the lock so live animation stays fluid
        res = run_policy_comparison(
            counts=counts,
            modal_mix=mix,
            signal_config=cfg,
            duration=duration,
            seed=42,
            include_emergencies=True,
        )
        with self.lock:
            self.last_comparison = res
        return _comparison_to_dict(res)

    def run_benchmark_all(self, duration: float = 240.0) -> Dict[str, Any]:
        with self.lock:
            scenarios = list(self.scenarios)
            cfg = SignalConfig(
                g_min=self.signal_config.g_min,
                g_max=self.signal_config.g_max,
                t_yellow=self.signal_config.t_yellow,
                t_all_red=self.signal_config.t_all_red,
                w_max=self.signal_config.w_max,
                t_fixed_green=self.signal_config.t_fixed_green,
            )
        bench = run_all_scenarios_benchmark(scenarios, signal_config=cfg, duration=duration)
        rows = []
        for name, res in bench:
            rows.append(
                {
                    "scenario": name,
                    "fixed_avg": round(res.fixed.avg_wait, 1),
                    "adaptive_avg": round(res.adaptive.avg_wait, 1),
                    "saved_pct": round(res.avg_wait_reduction_pct, 1),
                    "fixed_max": round(res.fixed.max_wait, 1),
                    "adaptive_max": round(res.adaptive.max_wait, 1),
                    "fixed_emerg": round(res.fixed.emergency_avg_wait, 1),
                    "adaptive_emerg": round(res.adaptive.emergency_avg_wait, 1),
                    "fixed_viol": res.fixed.w_max_violations,
                    "adaptive_viol": res.adaptive.w_max_violations,
                }
            )
        return {"rows": rows}

    def export_last_comparison_csv(self) -> str:
        with self.lock:
            res = self.last_comparison
        if res is None:
            self.run_compare(duration=240.0)
            with self.lock:
                res = self.last_comparison
        assert res is not None

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["# Summary Comparison", f"Duration={res.duration}s", f"W_max={res.w_max}s"])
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
        for s in (res.fixed, res.adaptive):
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
        for i, t_val in enumerate(res.fixed.series_t):
            writer.writerow(
                [
                    t_val,
                    res.fixed.series_avg_wait[i],
                    res.adaptive.series_avg_wait[i],
                    res.fixed.series_max_wait[i],
                    res.adaptive.series_max_wait[i],
                    res.fixed.series_queue_len[i],
                    res.adaptive.series_queue_len[i],
                    res.fixed.series_cleared[i],
                    res.adaptive.series_cleared[i],
                ]
            )
        return buf.getvalue()

    # --- Multi-Junction Arterial Corridor Methods ---
    def set_mode(self, mode: str) -> Dict[str, Any]:
        m = mode.lower()
        if m not in ("corridor", "single"):
            raise ValueError(f"Invalid mode: {mode}")
        with self.lock:
            self.mode = m
            self._accum = 0.0
        return {"ok": True, "mode": self.mode}

    def get_corridor_state(self, include_static: bool = True) -> Dict[str, Any]:
        with self.lock:
            snap = self.corridor.get_snapshot(include_static=include_static)
            snap["mode"] = self.mode
            snap["paused"] = self.paused
            snap["speed_mult"] = self.speed_mult
            if self.corridor.last_mission_event:
                self.corridor_toast = self.corridor.last_mission_event
            snap["toast"] = self.corridor_toast
            return snap

    def corridor_dispatch_facility(
        self, facility: str, house_id: Optional[str] = None
    ) -> Dict[str, Any]:
        with self.lock:
            veh, msg = self.corridor.dispatch_from_facility(facility, house_id=house_id)
            self.corridor_toast = msg
            return {
                "ok": veh is not None,
                "toast": msg,
                "vid": veh.vid if veh else None,
                "house_id": veh.mission_house_id if veh else None,
            }

    def corridor_dispatch(
        self, junction: str, approach: str, vtype: str, burst: int = 1
    ) -> Dict[str, Any]:
        with self.lock:
            cnt, msg = self.corridor.dispatch_vehicle(junction, approach, vtype, burst)
            self.corridor_toast = msg
            return {"ok": True, "spawned": cnt, "toast": msg}

    def corridor_trigger_pedestrians(self, junction: str, count: int = 6) -> Dict[str, Any]:
        with self.lock:
            cnt = self.corridor.spawn_pedestrians(junction, count=count, trigger_request=True)
            self.corridor_toast = f"Zebra Crossing triggered at {junction} (+{cnt} pedestrians)"
            return {"ok": True, "spawned": cnt, "toast": self.corridor_toast}

    def corridor_set_policy(self, policy_str: str) -> Dict[str, Any]:
        pol = parse_policy(policy_str)
        with self.lock:
            self.corridor.set_policy(pol)
            info = get_algorithms_info().get(pol.value)
            if info:
                suffix = "Blank fallback" if not info["implemented"] else info["status"]
                self.corridor_toast = f"Switched to {info['label']} ({info['file']} — {suffix})"
            else:
                self.corridor_toast = f"Corridor policy switched to {pol.value}"
            return {"ok": True, "policy": pol.value, "toast": self.corridor_toast}

    def corridor_set_playback(
        self,
        paused: Optional[bool] = None,
        speed_mult: Optional[float] = None,
        auto_spawn: Optional[bool] = None,
        auto_pedestrians: Optional[bool] = None,
        reset: bool = False,
        stop: bool = False,
        reload: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            if paused is not None:
                self.paused = bool(paused)
                self.corridor_toast = "Simulation stopped." if self.paused else "Simulation resumed."
            if speed_mult is not None:
                self.speed_mult = max(0.25, min(8.0, float(speed_mult)))
            if auto_spawn is not None:
                self.corridor.auto_spawn = bool(auto_spawn)
            if auto_pedestrians is not None:
                self.corridor.auto_pedestrians = bool(auto_pedestrians)
            if stop:
                self.paused = True
                self._accum = 0.0
                self.corridor_toast = "Simulation stopped. Click Start to resume or Reload to clear."
            if reload or reset:
                pol = self.corridor.policy
                prof = self.corridor.demand_profile
                a_sp = self.corridor.auto_spawn
                a_ped = self.corridor.auto_pedestrians
                cur_hr = self.corridor.sim_hour
                self.corridor = CorridorSimulation(
                    signal_config=SignalConfig(
                        g_min=self.corridor.signal_config.g_min,
                        g_max=self.corridor.signal_config.g_max,
                        w_max=self.corridor.signal_config.w_max,
                        t_fixed_green=self.corridor.signal_config.t_fixed_green,
                    ),
                    policy=pol,
                    seed=42,
                    auto_spawn=a_sp,
                    auto_pedestrians=a_ped,
                    demand_profile=prof,
                    sim_hour=cur_hr,
                    seed_initial=(not reload),
                )
                self._accum = 0.0
                if reload:
                    self.paused = False
                    self.corridor_toast = "Reloaded — all vehicles cleared (0 active)."
                else:
                    self.corridor_toast = f"Corridor reset ({prof})"
            return {
                "ok": True,
                "paused": self.paused,
                "speed_mult": self.speed_mult,
                "auto_spawn": self.corridor.auto_spawn,
                "auto_pedestrians": self.corridor.auto_pedestrians,
                "toast": self.corridor_toast,
            }

    def corridor_set_demand(self, profile: str) -> Dict[str, Any]:
        with self.lock:
            self.corridor.set_demand_profile(profile, seed_initial=True)
            self.corridor_toast = f"Applied corridor demand profile: {profile}"
            return {"ok": True, "toast": self.corridor_toast}

    def corridor_set_time_of_day(self, hour: float, reseed: bool = True) -> Dict[str, Any]:
        with self.lock:
            self.corridor.set_time_of_day(hour, reseed=reseed)
            hh = int(self.corridor.sim_hour)
            mm = int(round((self.corridor.sim_hour - hh) * 60)) % 60
            self.corridor_toast = f"Time of Day set to {hh:02d}:{mm:02d} ({self.corridor.demand_profile})"
            return {"ok": True, "sim_hour": self.corridor.sim_hour, "toast": self.corridor_toast}

    def reload_algorithm(self) -> Dict[str, Any]:
        with self.lock:
            info = reload_all_algorithms()
            errs = [f"{v['file']}: {v['error']}" for v in info.values() if v.get("error")]
            active = [v["file"] for v in info.values() if v.get("implemented")]
            if errs:
                self.corridor_toast = "Reload warning: " + "; ".join(errs)
            else:
                self.corridor_toast = (
                    "Reloaded all 3 algorithm files! Active: " + ", ".join(active or ["None"])
                )
            self.last_toast = self.corridor_toast
            return {"ok": len(errs) == 0, "algorithms": info, "toast": self.corridor_toast}

    def corridor_run_compare(self, duration: float = 180.0) -> Dict[str, Any]:
        with self.lock:
            prof = self.corridor.demand_profile
            sim_hour = self.corridor.sim_hour
            cfg = SignalConfig(
                g_min=self.corridor.signal_config.g_min,
                g_max=self.corridor.signal_config.g_max,
                w_max=self.corridor.signal_config.w_max,
                t_fixed_green=self.corridor.signal_config.t_fixed_green,
            )
        res = run_corridor_comparison(
            demand_profile=prof, signal_config=cfg, duration=duration, seed=42, sim_hour=sim_hour
        )
        with self.lock:
            self.last_corridor_comparison = res
        return res

    def export_corridor_comparison_csv(self) -> str:
        with self.lock:
            res = self.last_corridor_comparison
        if res is None:
            res = self.corridor_run_compare(duration=180.0)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["# Corridor Multi-Algorithm Comparison", f"Profile={res['demand_profile']}", f"Duration={res['duration']}s"])
        writer.writerow(["Policy", "File", "Status", "Avg_Wait_s", "Max_Wait_s", "Throughput", "Emergency_Avg_Wait_s", "Peds_Crossed", "Missions"])
        for key in ("fixed", "algo_1", "algo_2", "algo_3"):
            if key in res:
                s = res[key]
                status = "Implemented" if s.get("implemented", True) else "Blank"
                writer.writerow([s["policy"], s.get("file", "fixed"), status, s["avg_wait"], s["max_wait"], s["throughput"], s["emergency_avg_wait"], s["peds_crossed"], s.get("missions_completed", 0)])
        writer.writerow([])
        header = ["Time_s", "Fixed_Avg_Wait_s", "Algo1_Avg_Wait_s"]
        if res["algo_2"].get("implemented"):
            header.append("Algo2_Avg_Wait_s")
        if res["algo_3"].get("implemented"):
            header.append("Algo3_Avg_Wait_s")
        header.append("Algo1_Max_Wait_s")
        writer.writerow(header)
        for i, t_val in enumerate(res["fixed"]["series_t"]):
            row = [t_val, res["fixed"]["series_avg_wait"][i], res["algo_1"]["series_avg_wait"][i]]
            if res["algo_2"].get("implemented"):
                row.append(res["algo_2"]["series_avg_wait"][i])
            if res["algo_3"].get("implemented"):
                row.append(res["algo_3"]["series_avg_wait"][i])
            row.append(res["algo_1"]["series_max_wait"][i])
            writer.writerow(row)
        return buf.getvalue()


def make_handler(service: WebSimService):
    """Build HTTP handler bound to the shared WebSimService instance."""

    class TrafficHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep console clean

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length).decode("utf-8")
            return json.loads(body) if body.strip() else {}

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if not WEB_INDEX_PATH.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "web/index.html not found")
                    return
                raw = WEB_INDEX_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/state":
                self._send_json(service.get_state())
                return

            if path == "/api/corridor/state":
                inc = "static=0" not in self.path
                self._send_json(service.get_corridor_state(include_static=inc))
                return

            if path == "/api/corridor/export_csv":
                csv_str = service.export_corridor_comparison_csv()
                raw = csv_str.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition", 'attachment; filename="corridor_comparison_report.csv"'
                )
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/export_csv":
                csv_str = service.export_last_comparison_csv()
                raw = csv_str.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition", 'attachment; filename="policy_comparison_report.csv"'
                )
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                data = self._read_json()
                if path == "/api/dispatch":
                    res = service.dispatch(
                        str(data.get("approach", "NORTH")),
                        str(data.get("vtype", "CAR")),
                        int(data.get("burst", 1)),
                    )
                    self._send_json(res)
                elif path == "/api/policy":
                    self._send_json(service.set_policy(str(data.get("policy", "ADAPTIVE"))))
                elif path == "/api/playback":
                    self._send_json(
                        service.set_playback(
                            paused=data.get("paused"),
                            speed_mult=data.get("speed_mult"),
                            auto_spawn=data.get("auto_spawn"),
                            reset=bool(data.get("reset", False)),
                            stop=bool(data.get("stop", False)),
                            reload=bool(data.get("reload", False)),
                        )
                    )
                elif path == "/api/bounds":
                    self._send_json(
                        service.set_bounds(
                            float(data.get("g_min", 8.0)),
                            float(data.get("g_max", 35.0)),
                            float(data.get("w_max", 45.0)),
                            float(data.get("t_fixed_green", 20.0)),
                        )
                    )
                elif path == "/api/counts":
                    self._send_json(
                        service.apply_counts(
                            dict(data.get("counts", {})),
                            scenario_name=data.get("scenario_name"),
                        )
                    )
                elif path == "/api/scenario":
                    self._send_json(service.select_scenario(str(data.get("name", ""))))
                elif path == "/api/upload_csv":
                    self._send_json(service.upload_csv_text(str(data.get("csv_text", ""))))
                elif path == "/api/compare":
                    self._send_json(service.run_compare(float(data.get("duration", 240.0))))
                elif path == "/api/benchmark_all":
                    self._send_json(service.run_benchmark_all(float(data.get("duration", 240.0))))
                elif path == "/api/mode":
                    self._send_json(service.set_mode(str(data.get("mode", "corridor"))))
                elif path == "/api/corridor/dispatch_facility":
                    self._send_json(
                        service.corridor_dispatch_facility(
                            str(data.get("facility", "H1")),
                            house_id=data.get("house_id"),
                        )
                    )
                elif path == "/api/corridor/dispatch":
                    self._send_json(
                        service.corridor_dispatch(
                            str(data.get("junction", "J1")),
                            str(data.get("approach", "NORTH")),
                            str(data.get("vtype", "CAR")),
                            int(data.get("burst", 1)),
                        )
                    )
                elif path == "/api/corridor/pedestrians":
                    self._send_json(
                        service.corridor_trigger_pedestrians(
                            str(data.get("junction", "J4")),
                            int(data.get("count", 6)),
                        )
                    )
                elif path == "/api/corridor/policy":
                    self._send_json(service.corridor_set_policy(str(data.get("policy", "ADAPTIVE"))))
                elif path == "/api/corridor/playback":
                    self._send_json(
                        service.corridor_set_playback(
                            paused=data.get("paused"),
                            speed_mult=data.get("speed_mult"),
                            auto_spawn=data.get("auto_spawn"),
                            auto_pedestrians=data.get("auto_pedestrians"),
                            reset=bool(data.get("reset", False)),
                            stop=bool(data.get("stop", False)),
                            reload=bool(data.get("reload", False)),
                        )
                    )
                elif path == "/api/corridor/demand":
                    self._send_json(service.corridor_set_demand(str(data.get("level", "Morning Rush"))))
                elif path == "/api/corridor/time_of_day":
                    self._send_json(
                        service.corridor_set_time_of_day(
                            float(data.get("hour", 8.5)),
                            reseed=bool(data.get("reseed", True)),
                        )
                    )
                elif path == "/api/reload_algorithm":
                    self._send_json(service.reload_algorithm())
                elif path == "/api/corridor/compare":
                    self._send_json(service.corridor_run_compare(float(data.get("duration", 180.0))))
                else:
                    self._send_json({"ok": False, "error": f"Unknown API: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return TrafficHTTPHandler


def run_server(
    host: str = "127.0.0.1", port: int = 8765, initial_scenario: Optional[str] = None
) -> None:
    """Start the local web simulator server and block until interrupted."""
    service = WebSimService(initial_scenario=initial_scenario)
    service.start_loop()
    server = ThreadingHTTPServer((host, port), make_handler(service))
    print(f"PS03 Web Simulator running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.stop_loop()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="PS03 Adaptive Traffic Web Simulator Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scenario", default=None)
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, initial_scenario=args.scenario)


if __name__ == "__main__":
    main()
