"""Tests for run launcher, 3 algorithm files (Algo 1 + Algo 2 Green Wave + Blank Algo 3), Office peaks, and Web API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import algorithm_1_best
import algorithm_2_custom
import algorithm_3_custom
import run as run_launcher
from controller import (
    get_algorithms_info,
    is_algorithm_implemented,
    reload_all_algorithms,
)
from corridor_sim import (
    FACILITIES,
    HOUSES,
    MAX_ACTIVE_VEHICLES,
    MAX_MANUAL_BURST,
    CorridorSimulation,
    find_segment_route,
    run_corridor_comparison,
)
from models import (
    Approach,
    ControlPolicy,
    SignalConfig,
    get_time_period,
    parse_policy,
)
from simulation import TrafficSimulation


class TestThreeAlgorithmFiles(unittest.TestCase):
    def test_algo1_algo2_active_and_algo3_blank_detection(self) -> None:
        self.assertEqual(get_time_period(8.5), "MORNING_PEAK")
        self.assertEqual(get_time_period(13.0), "MIDDAY")
        self.assertEqual(get_time_period(18.0), "EVENING_PEAK")
        self.assertEqual(get_time_period(23.0), "NIGHT")

        cfg = SignalConfig(g_min=8.0, g_max=35.0, w_max=45.0)
        for period in ("MORNING_PEAK", "MIDDAY", "EVENING_PEAK", "NIGHT"):
            g = algorithm_1_best.compute_bounded_green_by_time_of_day(
                18.0, 5.0, Approach.WEST, period, cfg, is_office_corridor=True
            )
            self.assertGreaterEqual(g, cfg.g_min)
            self.assertLessEqual(g, cfg.g_max)

        g_morn = algorithm_1_best.compute_bounded_green_by_time_of_day(
            18.0, 0.0, Approach.WEST, "MORNING_PEAK", cfg, True
        )
        g_mid = algorithm_1_best.compute_bounded_green_by_time_of_day(
            18.0, 0.0, Approach.WEST, "MIDDAY", cfg, True
        )
        self.assertGreaterEqual(g_morn, g_mid)

        info = reload_all_algorithms()
        self.assertTrue(is_algorithm_implemented(ControlPolicy.ADAPTIVE))
        self.assertTrue(is_algorithm_implemented(ControlPolicy.ALGO_2))
        self.assertFalse(is_algorithm_implemented(ControlPolicy.ALGO_3))
        self.assertEqual(info["ADAPTIVE"]["file"], "algorithm_1_best.py")
        self.assertEqual(info["ALGO_2"]["file"], "algorithm_2_custom.py")
        self.assertEqual(info["ALGO_2"]["name"], "Adaptive Green Wave")
        self.assertEqual(info["ALGO_3"]["file"], "algorithm_3_custom.py")
        self.assertTrue(hasattr(algorithm_3_custom, "decide_signal_phase"))

    def test_algo2_green_wave_offsets_and_bounded_green(self) -> None:
        # Morning peak southbound progression along Chord Rd (J1 -> J5)
        offsets_morn = [algorithm_2_custom.get_green_wave_plan(j, "MORNING_PEAK") for j in ("J1", "J2", "J3", "J4", "J5")]
        for app, off, cyc, band in offsets_morn:
            self.assertEqual(app, Approach.NORTH)
            self.assertGreater(cyc, band)
        for i in range(len(offsets_morn) - 1):
            self.assertAlmostEqual(offsets_morn[i + 1][1] - offsets_morn[i][1], 8.8, places=2)

        # Evening peak reverses northbound along J5 -> J1
        app_j5, off_j5, _, _ = algorithm_2_custom.get_green_wave_plan("J5", "EVENING_PEAK")
        app_j1, off_j1, _, _ = algorithm_2_custom.get_green_wave_plan("J1", "EVENING_PEAK")
        self.assertEqual(app_j5, Approach.SOUTH)
        self.assertEqual(app_j1, Approach.SOUTH)
        self.assertGreater(off_j1, off_j5)

        cfg = SignalConfig(g_min=8.0, g_max=35.0, w_max=45.0)
        for period in ("MORNING_PEAK", "MIDDAY", "EVENING_PEAK", "NIGHT"):
            g = algorithm_2_custom.compute_bounded_green_by_time_of_day(
                22.0, 6.0, Approach.NORTH, period, cfg, is_office_corridor=True
            )
            self.assertGreaterEqual(g, cfg.g_min)
            self.assertLessEqual(g, cfg.g_max)

        # Step CorridorSimulation under Green Wave (ALGO_2) and verify wave reasons + sync sim_time
        csim = CorridorSimulation(policy=ControlPolicy.ALGO_2, sim_hour=8.5, auto_spawn=True, auto_pedestrians=False)
        gw_reasons = []
        for _ in range(400):
            csim.step(0.05)
            for jn in csim.junctions.values():
                if "GW:" in jn.controller.reason:
                    gw_reasons.append(jn.controller.reason)
        self.assertGreater(len(gw_reasons), 0)
        self.assertAlmostEqual(csim.junctions["J3"].controller.sim_time, csim.sim_time, places=3)

    def test_algo2_active_and_algo3_blank_fallback_in_simulations(self) -> None:
        for pol in (ControlPolicy.ALGO_2, ControlPolicy.ALGO_3):
            csim = CorridorSimulation(policy=pol, auto_spawn=True, auto_pedestrians=False)
            for _ in range(100):
                csim.step(0.05)
            snap = csim.get_snapshot(include_static=False)
            self.assertEqual(snap["policy"], pol.value)

            ss = TrafficSimulation(policy=pol, auto_spawn=True)
            for _ in range(100):
                ss.step(0.05)
            self.assertEqual(ss.controller.policy, pol)


class TestCorporateOfficeAndLauncher(unittest.TestCase):
    def test_corporate_office_morning_inward_and_evening_outward(self) -> None:
        sim_morn = CorridorSimulation(
            policy=ControlPolicy.ALGO_2, sim_hour=8.5, auto_spawn=True, auto_pedestrians=False
        )
        for _ in range(1800):
            sim_morn.step(0.05)
        self.assertGreaterEqual(sim_morn.office_arrivals, 1)

        sim_eve = CorridorSimulation(
            policy=ControlPolicy.ALGO_2, sim_hour=18.0, auto_spawn=True, auto_pedestrians=False
        )
        for _ in range(400):
            sim_eve.step(0.05)
        self.assertGreater(sim_eve.office_departures, 0)

    def test_all_facilities_can_route_to_all_six_houses_and_back(self) -> None:
        for fac in FACILITIES:
            for house in HOUSES:
                out_r = find_segment_route(fac["seg_id"], house["out_seg"])
                ret_r = find_segment_route(house["ret_seg"], fac["ret_seg"])
                self.assertGreaterEqual(len(out_r), 2)
                self.assertGreaterEqual(len(ret_r), 2)

    def test_comparison_web_service_and_run_launcher(self) -> None:
        res = run_corridor_comparison(demand_profile="Morning Rush", duration=90.0, seed=42, sim_hour=8.5)
        self.assertNotIn("ai_ml", res)
        for k in ("fixed", "adaptive", "algo_1", "algo_2", "algo_3"):
            self.assertIn(k, res)
        self.assertTrue(res["algo_1"]["implemented"])
        self.assertTrue(res["algo_2"]["implemented"])
        self.assertFalse(res["algo_3"]["implemented"])

        self.assertEqual(parse_policy("ALGO_1"), ControlPolicy.ADAPTIVE)
        self.assertEqual(parse_policy("ALGO_2"), ControlPolicy.ALGO_2)
        self.assertEqual(parse_policy("ALGO_3"), ControlPolicy.ALGO_3)

        from web_server import WebSimService

        svc = WebSimService()
        for pol in ("FIXED", "ALGO_1", "ALGO_2", "ALGO_3", "ADAPTIVE"):
            self.assertTrue(svc.corridor_set_policy(pol)["ok"])
        self.assertTrue(svc.reload_algorithm()["ok"])
        csv_text = svc.export_corridor_comparison_csv()
        self.assertIn("algorithm_1_best.py", csv_text)
        self.assertIn("algorithm_2_custom.py", csv_text)
        self.assertIn("Algo2_Avg_Wait_s", csv_text)

        self.assertEqual(get_algorithms_info()["ADAPTIVE"]["implemented"], True)
        self.assertEqual(get_algorithms_info()["ALGO_2"]["implemented"], True)

    def test_reload_clears_vehicles_stop_halts_and_vehicle_cap(self) -> None:
        from web_server import WebSimService

        svc = WebSimService()
        self.assertGreater(len(svc.corridor.vehicles), 0)
        res_reload = svc.corridor_set_playback(reload=True)
        self.assertTrue(res_reload["ok"])
        self.assertEqual(len(svc.corridor.vehicles), 0)
        self.assertEqual(len(svc.corridor.pedestrians), 0)
        self.assertEqual(svc.corridor.sim_time, 0.0)

        res_stop = svc.corridor_set_playback(stop=True)
        self.assertTrue(res_stop["paused"])
        self.assertTrue(svc.paused)

        self.assertGreater(len(svc.sim.vehicles), 0)
        self.assertTrue(svc.set_playback(reload=True)["ok"])
        self.assertEqual(len(svc.sim.vehicles), 0)
        self.assertTrue(svc.set_playback(stop=True)["paused"])
        self.assertTrue(svc.paused)

        csim = CorridorSimulation(policy=ControlPolicy.ADAPTIVE, auto_spawn=True, auto_pedestrians=True)
        spawned, _ = csim.dispatch_vehicle("J1", "NORTH", "CAR", burst=10)
        self.assertLessEqual(spawned, MAX_MANUAL_BURST)
        for _ in range(4000):  # 200s
            csim.step(0.05)
        self.assertLessEqual(len(csim.vehicles), MAX_ACTIVE_VEHICLES)
        self.assertTrue(callable(run_launcher.main))


if __name__ == "__main__":
    unittest.main()
