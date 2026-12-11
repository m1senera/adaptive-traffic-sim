"""Comprehensive unit and UI smoke tests for PS03 Adaptive Traffic Signal Management."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from comparison import run_policy_comparison
from controller import TrafficSignalController
from datasets import DEFAULT_DATASET_PATH, load_scenarios_from_csv
from geometry import S_STOP, evaluate_pose
from models import (
    CLOCKWISE_APPROACHES,
    Approach,
    ApproachMetrics,
    ControlPolicy,
    SignalColor,
    SignalConfig,
    TurnType,
    VehicleType,
)
from simulation import TrafficSimulation


class TestGeometry(unittest.TestCase):
    def test_pose_continuity_and_finite_headings(self) -> None:
        for app in CLOCKWISE_APPROACHES:
            for lane, turn in ((0, TurnType.STRAIGHT), (0, TurnType.LEFT), (1, TurnType.STRAIGHT), (1, TurnType.RIGHT)):
                prev_x, prev_y, _, _, s_exit, _ = evaluate_pose(app, lane, turn, 0.0)
                self.assertGreater(s_exit, 100.0)
                for step in range(1, 320):
                    s = step * 0.5
                    x, y, h, cap, _, _ = evaluate_pose(app, lane, turn, s)
                    self.assertTrue(math.isfinite(x))
                    self.assertTrue(math.isfinite(y))
                    self.assertTrue(math.isfinite(h))
                    self.assertGreater(cap, 0.0)
                    dist = math.hypot(x - prev_x, y - prev_y)
                    self.assertLessEqual(dist, 0.52, f"Discontinuity on {app} lane={lane} turn={turn} at s={s}")
                    prev_x, prev_y = x, y


class TestPhysicsAndWave(unittest.TestCase):
    def test_cascading_startup_reaction_wave_and_no_overlap(self) -> None:
        cfg = SignalConfig(g_min=20.0, g_max=35.0)
        # Start GREEN on EAST so NORTH is RED while queuing
        sim = TrafficSimulation(signal_config=cfg, policy=ControlPolicy.FIXED, seed=7, auto_spawn=False)
        sim.controller.active_approach = Approach.EAST

        cars = []
        s_pos = S_STOP - 0.6
        for _ in range(4):
            v = sim.spawn_vehicle(Approach.NORTH, VehicleType.CAR, lane=0, turn=TurnType.STRAIGHT, force=True, seed_s=s_pos)
            self.assertIsNotNone(v)
            v.is_stopped = True
            v.v = 0.0
            cars.append(v)
            s_pos -= v.length + 2.2

        # Advance 1s under red so all cars remain stopped
        for _ in range(20):
            sim.step(0.05)
        for c in cars:
            self.assertTrue(c.is_stopped)
            self.assertIsNone(c.first_move_time)

        # Switch NORTH to GREEN directly and observe start-up wave
        sim.controller.active_approach = Approach.NORTH
        sim.controller.phase_state = sim.controller.phase_state.GREEN
        sim.controller.phase_timer = 0.0
        sim.controller.allocated_green = 25.0

        for _ in range(200):  # 10s
            sim.step(0.05)
            # Check zero overlaps on NORTH lane 0
            north_lane0 = sorted(
                [v for v in sim.vehicles if v.approach == Approach.NORTH and v.lane == 0],
                key=lambda v: v.s,
                reverse=True,
            )
            for idx in range(len(north_lane0) - 1):
                lead = north_lane0[idx]
                fol = north_lane0[idx + 1]
                self.assertGreater(lead.s - lead.length - fol.s, 0.2)

        start_times = [c.first_move_time for c in cars]
        self.assertTrue(all(t is not None for t in start_times), f"Missing start times: {start_times}")
        for i in range(len(start_times) - 1):
            gap_t = start_times[i + 1] - start_times[i]
            self.assertGreaterEqual(
                gap_t,
                0.35,
                f"Expected cascading delay >= 0.35s between car {i} and {i+1}, got {start_times}",
            )

    def test_heterogeneous_acceleration_ordering(self) -> None:
        results = {}
        for vt in (VehicleType.BIKE, VehicleType.CAR, VehicleType.HEAVY):
            sim = TrafficSimulation(policy=ControlPolicy.FIXED, seed=11, auto_spawn=False)
            sim.controller.active_approach = Approach.NORTH
            veh = sim.spawn_vehicle(Approach.NORTH, vt, lane=1, turn=TurnType.STRAIGHT, force=True, seed_s=20.0)
            veh.v = 0.0
            veh.is_stopped = False
            veh.reaction_jitter = 0.0
            t_reach = None
            for _ in range(300):
                sim.step(0.05)
                if veh.v >= 5.0 and t_reach is None:
                    t_reach = sim.sim_time
                    break
            self.assertIsNotNone(t_reach, f"{vt} failed to reach 5 m/s")
            results[vt] = t_reach

        self.assertLess(results[VehicleType.BIKE], results[VehicleType.CAR])
        self.assertLess(results[VehicleType.CAR], results[VehicleType.HEAVY])


class TestAdaptiveController(unittest.TestCase):
    def test_bounded_green_durations(self) -> None:
        cfg = SignalConfig(g_min=8.0, g_max=35.0, w_max=45.0)
        ctrl = TrafficSignalController(config=cfg, policy=ControlPolicy.ADAPTIVE)
        for pcu in (0.0, 2.0, 10.0, 40.0, 120.0):
            for other_wait in (0.0, 15.0, 38.0):
                g = ctrl.compute_bounded_green(pcu, other_wait)
                self.assertGreaterEqual(g, cfg.g_min)
                self.assertLessEqual(g, cfg.g_max)

    def test_predefined_emergency_priority_ambulance_and_fire_truck(self) -> None:
        for em_type in (VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK):
            cfg = SignalConfig(g_min=8.0, g_max=35.0, min_preempt_green=2.0)
            sim = TrafficSimulation(signal_config=cfg, policy=ControlPolicy.ADAPTIVE, seed=5, auto_spawn=False)
            # NORTH is GREEN initially; spawn emergency on EAST (RED)
            sim.spawn_vehicle(Approach.NORTH, VehicleType.CAR, lane=0, force=True, seed_s=S_STOP - 2.0)
            em = sim.spawn_vehicle(Approach.EAST, em_type, lane=1, turn=TurnType.STRAIGHT, force=True, seed_s=S_STOP - 10.0)
            self.assertIsNotNone(em)

            turned_green = False
            for _ in range(250):  # up to 12.5s
                sim.step(0.05)
                if sim.controller.get_signal_color(Approach.EAST) == SignalColor.GREEN:
                    turned_green = True
                    break
            self.assertTrue(turned_green, f"{em_type} on EAST did not preempt signal within 12.5s")

            # Verify it holds until emergency clears stop line
            while not em.has_cleared_stop and sim.sim_time < 40.0:
                sim.step(0.05)
                if sim.controller.active_approach == Approach.EAST:
                    self.assertIn(
                        sim.controller.get_signal_color(Approach.EAST),
                        (SignalColor.GREEN, SignalColor.YELLOW),
                    )
            self.assertTrue(em.has_cleared_stop)

    def test_simultaneous_emergency_tie_breaker(self) -> None:
        cfg = SignalConfig()
        ctrl = TrafficSignalController(config=cfg, policy=ControlPolicy.ADAPTIVE)
        metrics = {a: ApproachMetrics(approach=a) for a in CLOCKWISE_APPROACHES}
        metrics[Approach.EAST].emergency_count = 1
        metrics[Approach.EAST].emergency_max_wait = 5.0
        metrics[Approach.EAST].emergency_highest_priority = 1  # Fire truck
        metrics[Approach.SOUTH].emergency_count = 1
        metrics[Approach.SOUTH].emergency_max_wait = 5.0
        metrics[Approach.SOUTH].emergency_highest_priority = 2  # Ambulance (higher rank)

        picked = ctrl._select_emergency_approach(metrics)
        self.assertEqual(picked, Approach.SOUTH)

    def test_maximum_waiting_interval_enforced(self) -> None:
        cfg = SignalConfig(g_min=8.0, g_max=35.0, w_max=30.0)
        sim = TrafficSimulation(signal_config=cfg, policy=ControlPolicy.ADAPTIVE, seed=21, auto_spawn=False)
        sim.apply_vehicle_counts(
            {Approach.NORTH: 1, Approach.EAST: 28, Approach.SOUTH: 0, Approach.WEST: 28},
            seed_initial=False,
        )
        # Put one car waiting on NORTH, and heavy continuous stream on EAST/WEST
        north_car = sim.spawn_vehicle(Approach.NORTH, VehicleType.CAR, lane=0, force=True, seed_s=S_STOP - 1.0)
        north_car.is_stopped = True
        north_car.v = 0.0
        sim.controller.active_approach = Approach.EAST
        sim.auto_spawn = True

        max_north_wait = 0.0
        north_served = False
        for _ in range(900):  # 45s
            sim.step(0.05)
            if not north_car.has_cleared_stop:
                max_north_wait = max(max_north_wait, north_car.wait_time)
            else:
                north_served = True
                break

        self.assertTrue(north_served, "Waiting North car was starved beyond 45s")
        self.assertLessEqual(max_north_wait, cfg.w_max + 1.5)


class TestDispatchDatasetComparison(unittest.TestCase):
    def test_manual_dispatch_all_types_no_overlap(self) -> None:
        sim = TrafficSimulation(policy=ControlPolicy.ADAPTIVE, seed=9, auto_spawn=False)
        for app in CLOCKWISE_APPROACHES:
            for vt in VehicleType:
                veh = sim.spawn_vehicle(app, vt, force=True)
                self.assertIsNotNone(veh)
        # Verify no two vehicles in the same (approach, lane) overlap
        for app in CLOCKWISE_APPROACHES:
            for lane in (0, 1):
                vehs = sorted(
                    [v for v in sim.vehicles if v.approach == app and v.lane == lane],
                    key=lambda v: v.s,
                    reverse=True,
                )
                for i in range(len(vehs) - 1):
                    self.assertGreater(vehs[i].s - vehs[i].length - vehs[i + 1].s, 0.5)

    def test_dataset_and_adaptive_outperforms_fixed_in_morning_rush(self) -> None:
        scenarios = load_scenarios_from_csv(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(len(scenarios), 5)
        morning = scenarios[0]

        res1 = run_policy_comparison(morning.counts, morning.modal_mix, SignalConfig(), duration=240.0, seed=42)
        res2 = run_policy_comparison(morning.counts, morning.modal_mix, SignalConfig(), duration=240.0, seed=42)
        self.assertAlmostEqual(res1.adaptive.avg_wait, res2.adaptive.avg_wait, places=4)
        self.assertLess(res1.adaptive.avg_wait, res1.fixed.avg_wait)
        self.assertLess(res1.adaptive.emergency_avg_wait, res1.fixed.emergency_avg_wait)


class TestTkinterUISmoke(unittest.TestCase):
    def test_ui_dispatch_buttons_and_comparison_dialog(self) -> None:
        from ui import TrafficSimApp

        app = TrafficSimApp()
        try:
            app.update()
            # Test side-panel dispatch buttons for all 6 vehicle types
            for vt in (
                VehicleType.AMBULANCE,
                VehicleType.FIRE_TRUCK,
                VehicleType.CAR,
                VehicleType.SCOOTER,
                VehicleType.BIKE,
                VehicleType.HEAVY,
            ):
                app.dispatch_vehicle(vt)

            app.count_vars[Approach.NORTH].set(18)
            app.apply_counts()

            t0 = time.perf_counter()
            for _ in range(15):
                app.step_frame(0.05)
                app.update_idletasks()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
            self.assertLess(elapsed_ms, 80.0)

            dlg = app.open_comparison_dialog()
            dlg.update()
            dlg.render_charts()
            dlg.destroy()
        finally:
            app.destroy()


class TestWebSimService(unittest.TestCase):
    def test_web_service_state_dispatch_csv_and_compare(self) -> None:
        from web_server import WebSimService

        svc = WebSimService()
        state = svc.get_state()
        self.assertIn("vehicles", state)
        self.assertIn("signals", state)
        self.assertIn("approaches", state)
        self.assertEqual(set(state["signals"].keys()), {"NORTH", "EAST", "SOUTH", "WEST"})

        # Dispatch all 6 vehicle types including emergency preemption trigger
        for vt in ("AMBULANCE", "FIRE_TRUCK", "CAR", "SCOOTER", "BIKE", "HEAVY"):
            resp = svc.dispatch("EAST", vt, burst=2)
            self.assertTrue(resp["ok"])
            self.assertGreaterEqual(resp["spawned"], 1)

        # Policy switching and bounds updates
        svc.set_policy("FIXED")
        self.assertEqual(svc.get_state()["policy"], "FIXED")
        svc.set_policy("ADAPTIVE")
        self.assertEqual(svc.get_state()["policy"], "ADAPTIVE")
        svc.set_bounds(6.0, 30.0, 40.0, 18.0)
        self.assertEqual(svc.get_state()["bounds"]["w_max"], 40.0)

        # Counts and CSV upload
        svc.apply_counts({"NORTH": 15, "EAST": 10, "SOUTH": 5, "WEST": 8})
        self.assertEqual(svc.get_state()["counts"]["NORTH"], 15)
        csv_resp = svc.upload_csv_text(
            "scenario,north,east,south,west\nCustom Test,18,14,9,7\n"
        )
        self.assertTrue(csv_resp["ok"])
        self.assertEqual(svc.get_state()["counts"]["NORTH"], 18)

        # Comparison and CSV export
        cmp_res = svc.run_compare(duration=60.0)
        self.assertIn("fixed", cmp_res)
        self.assertIn("adaptive", cmp_res)
        csv_out = svc.export_last_comparison_csv()
        self.assertIn("Fixed_Avg_Wait_s", csv_out)


if __name__ == "__main__":
    unittest.main()
