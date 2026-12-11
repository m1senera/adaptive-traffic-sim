"""Unit tests for the multi-junction arterial corridor, facilities, and zebra crossings."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from corridor_sim import (
    FACILITIES,
    JUNCTIONS,
    SEGMENTS,
    TREE_BRANCHES,
    CorridorSimulation,
    _turn_control_points,
    evaluate_network_pose,
    run_corridor_comparison,
)
from geometry import STOP_OFFSET
from models import (
    CLOCKWISE_APPROACHES,
    ControlPolicy,
    SignalColor,
    SignalConfig,
    VehicleType,
)


class TestCorridorTopologyAndTurns(unittest.TestCase):
    def test_topology_counts_and_facilities(self) -> None:
        self.assertEqual(len(JUNCTIONS), 6)
        hospitals = [f for f in FACILITIES if f["kind"] == "HOSPITAL"]
        fire_stations = [f for f in FACILITIES if f["kind"] == "FIRE_STATION"]
        self.assertEqual(len(hospitals), 2)
        self.assertEqual(len(fire_stations), 1)
        self.assertGreaterEqual(len(TREE_BRANCHES), 20)

    def test_smooth_bezier_junction_turn_continuity(self) -> None:
        seg_in = SEGMENTS["E1_J1"]
        seg_out = SEGMENTS["J1_J2"]
        p0, p1, p2, arc_len, is_straight = _turn_control_points(seg_in, 0, seg_out, 0)
        self.assertFalse(is_straight)
        self.assertGreater(arc_len, 10.0)

        sim = CorridorSimulation(auto_spawn=False, auto_pedestrians=False)
        veh = sim._spawn_on_segment(
            "E1_J1", VehicleType.CAR, lane=0, s_pos=seg_in.length - 12.0, route=["E1_J1", "J1_J2"], force=True
        )
        self.assertIsNotNone(veh)
        prev_x, prev_y, _, _, _ = evaluate_network_pose(veh)
        for _ in range(180):
            veh.s += 0.25
            if veh.s >= seg_in.length - 9.3 + arc_len:
                break
            x, y, h, _, _ = evaluate_network_pose(veh)
            self.assertTrue(math.isfinite(x) and math.isfinite(y) and math.isfinite(h))
            self.assertLessEqual(math.hypot(x - prev_x, y - prev_y), 0.35)
            prev_x, prev_y = x, y


class TestFacilitiesAndZebraCrossings(unittest.TestCase):
    def test_hospitals_and_fire_station_dispatch_and_preemption(self) -> None:
        sim = CorridorSimulation(policy=ControlPolicy.ADAPTIVE, auto_spawn=False, auto_pedestrians=False)
        sim.vehicles.clear()
        amb1, msg1 = sim.dispatch_from_facility("H1")
        amb2, msg2 = sim.dispatch_from_facility("H2")
        fire, msg3 = sim.dispatch_from_facility("FS")
        self.assertIsNotNone(amb1)
        self.assertIsNotNone(amb2)
        self.assertIsNotNone(fire)
        self.assertIn("H1 Hospital", msg1)
        self.assertIn("H2 Hospital", msg2)
        self.assertIn("Fire Station", msg3)

        # Advance simulation and verify emergency preemption activates at J1 (for H1)
        saw_preempt = False
        for _ in range(400):  # 20s
            sim.step(0.05)
            if sim.junctions["J1"].controller.emergency_active:
                saw_preempt = True
                break
        self.assertTrue(saw_preempt)

    def test_zebra_crossing_all_red_and_pedestrian_crossing(self) -> None:
        sim = CorridorSimulation(
            signal_config=SignalConfig(g_min=6.0),
            policy=ControlPolicy.ADAPTIVE,
            auto_spawn=False,
            auto_pedestrians=False,
        )
        sim.vehicles.clear()
        sim.pedestrians.clear()

        # Spawn a car approaching J5 and trigger Zebra Crossing at J5
        seg = SEGMENTS["J4_J5"]
        car = sim._spawn_on_segment(
            "J4_J5", VehicleType.CAR, lane=0, s_pos=seg.length - STOP_OFFSET - 3.0, route=["J4_J5", "J5_S0"], force=True
        )
        self.assertIsNotNone(car)
        created = sim.spawn_pedestrians("J5", count=6, trigger_request=True)
        self.assertEqual(created, 6)

        entered_walk = False
        saw_all_red = False
        for _ in range(400):  # 20s
            sim.step(0.05)
            jn = sim.junctions["J5"]
            if jn.ped_state == "WALK":
                entered_walk = True
                colors = [jn.get_signal_color(a) for a in CLOCKWISE_APPROACHES]
                if all(c == SignalColor.RED for c in colors):
                    saw_all_red = True
            # Ensure car never enters crosswalk while pedestrians are crossing
            if any(p.junction_id == "J5" and p.state == "CROSSING" for p in sim.pedestrians):
                if car in sim.vehicles and car.current_seg_id == "J4_J5":
                    self.assertLessEqual(car.s, seg.length - STOP_OFFSET + 0.5)

        self.assertTrue(entered_walk)
        self.assertTrue(saw_all_red)
        self.assertGreaterEqual(sim.peds_crossed, 1)

    def test_corridor_comparison_and_web_service_api(self) -> None:
        res = run_corridor_comparison(demand_profile="Morning Rush", duration=140.0, seed=42)
        self.assertIn("fixed", res)
        self.assertIn("adaptive", res)
        self.assertLess(res["adaptive"]["emergency_avg_wait"], res["fixed"]["emergency_avg_wait"])

        from web_server import WebSimService

        svc = WebSimService()
        snap = svc.get_corridor_state(include_static=True)
        self.assertIn("map_static", snap)
        self.assertIn("junctions", snap)
        self.assertEqual(set(snap["junctions"].keys()), {"J1", "J2", "J3", "J4", "J5", "J6"})
        self.assertTrue(svc.corridor_dispatch_facility("H1", house_id="HOUSE_1")["ok"])
        self.assertTrue(svc.corridor_dispatch_facility("H2", house_id="HOUSE_6")["ok"])
        self.assertTrue(svc.corridor_dispatch_facility("FS", house_id="HOUSE_5")["ok"])
        self.assertIn("houses", snap["map_static"])
        self.assertEqual(len(snap["map_static"]["houses"]), 6)
        self.assertIn("corporate_office", snap["map_static"])
        self.assertTrue(svc.corridor_trigger_pedestrians("J4", count=4)["ok"])
        csv_txt = svc.export_corridor_comparison_csv()
        self.assertIn("Corridor Multi-Algorithm Comparison", csv_txt)

    def test_ambulance_and_fire_round_trip_to_house_and_back(self) -> None:
        sim = CorridorSimulation(
            policy=ControlPolicy.ADAPTIVE, auto_spawn=False, auto_pedestrians=False
        )
        sim.vehicles.clear()
        sim.pedestrians.clear()

        amb, _ = sim.dispatch_from_facility("H1", house_id="HOUSE_1")
        fire, _ = sim.dispatch_from_facility("FS", house_id="HOUSE_5")
        self.assertIsNotNone(amb)
        self.assertIsNotNone(fire)
        self.assertEqual(amb.mission_phase, "OUTBOUND")
        self.assertEqual(fire.mission_phase, "OUTBOUND")

        amb_phases = {amb.mission_phase}
        fire_phases = {fire.mission_phase}

        for _ in range(2000):  # up to 100s
            sim.step(0.05)
            if amb in sim.vehicles and amb.mission_phase:
                amb_phases.add(amb.mission_phase)
            if fire in sim.vehicles and fire.mission_phase:
                fire_phases.add(fire.mission_phase)
            if sim.missions_completed >= 2:
                break

        self.assertEqual(amb_phases, {"OUTBOUND", "ON_SCENE", "RETURNING"})
        self.assertEqual(fire_phases, {"OUTBOUND", "ON_SCENE", "RETURNING"})
        self.assertEqual(sim.missions_completed, 2)
        self.assertNotIn(amb, sim.vehicles)
        self.assertNotIn(fire, sim.vehicles)


if __name__ == "__main__":
    unittest.main()
