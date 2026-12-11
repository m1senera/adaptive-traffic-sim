"""High-contrast 2D vector canvas renderer for the 4-approach intersection."""

from __future__ import annotations

import math
import tkinter as tk
from typing import Dict, Iterable, List, Tuple

from geometry import (
    APPROACH_DIR,
    APPROACH_RIGHT,
    CROSSWALK_END,
    CROSSWALK_START,
    INNER_OFFSET,
    LANE_W,
    MEDIAN_HALF,
    OUTER_OFFSET,
    ROAD_HALF,
    STOP_OFFSET,
    WORLD_HALF,
    evaluate_pose,
)
from models import (
    CLOCKWISE_APPROACHES,
    Approach,
    ControlPolicy,
    PhaseState,
    SignalColor,
    TurnType,
    Vehicle,
    VehicleType,
)
from simulation import TrafficSimulation


def _rot_poly(
    cx: float,
    cy: float,
    heading: float,
    pts: Iterable[Tuple[float, float]],
    scale: float,
    w2s,
) -> List[float]:
    """Transform local vehicle-frame ``(forward, right)`` polygon points to screen coords."""
    ch = math.cos(heading)
    sh = math.sin(heading)
    # Local frame: +fwd along heading (cos h, sin h), +right perpendicular (-sin h, cos h)
    coords: List[float] = []
    for fwd, right in pts:
        wx = cx + fwd * ch - right * sh
        wy = cy + fwd * sh + right * ch
        sx, sy = w2s(wx, wy)
        coords.append(sx)
        coords.append(sy)
    return coords


class IntersectionRenderer:
    """Draws static intersection infrastructure and dynamic vehicles/signals onto a tk.Canvas."""

    def __init__(self, canvas: tk.Canvas) -> None:
        self.canvas: tk.Canvas = canvas
        self.width: int = 800
        self.height: int = 700
        self.scale: float = 4.5
        self.cx: float = 400.0
        self.cy: float = 350.0
        self._bg_built: bool = False
        self.canvas.bind("<Configure>", self._on_resize, add="+")

    def _on_resize(self, event: tk.Event) -> None:
        w = max(200, int(event.width))
        h = max(200, int(event.height))
        if w != self.width or h != self.height or not self._bg_built:
            self.width = w
            self.height = h
            self.scale = (min(w, h) - 28.0) / (2.0 * WORLD_HALF)
            self.cx = w * 0.5
            self.cy = h * 0.5
            self.rebuild_static()

    def w2s(self, wx: float, wy: float) -> Tuple[float, float]:
        """Convert metric world coords (meters) to canvas pixel coords."""
        return self.cx + wx * self.scale, self.cy + wy * self.scale

    def rebuild_static(self) -> None:
        """Render the static background, roads, markings, crosswalks, and urban blocks."""
        c = self.canvas
        c.delete("bg")
        self._bg_built = True

        # Ground backdrop
        c.create_rectangle(0, 0, self.width, self.height, fill="#111b16", outline="", tags="bg")

        # Four corner urban blocks with sidewalks, buildings, and trees
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        for sx, sy in corners:
            # Sidewalk slab
            x0, y0 = self.w2s(sx * ROAD_HALF, sy * ROAD_HALF)
            x1, y1 = self.w2s(sx * WORLD_HALF, sy * WORLD_HALF)
            c.create_rectangle(
                min(x0, x1),
                min(y0, y1),
                max(x0, x1),
                max(y0, y1),
                fill="#14231c",
                outline="#334155",
                width=2,
                tags="bg",
            )
            # Concrete sidewalk apron near intersection
            ax0, ay0 = self.w2s(sx * ROAD_HALF, sy * ROAD_HALF)
            ax1, ay1 = self.w2s(sx * (ROAD_HALF + 4.0), sy * (ROAD_HALF + 4.0))
            c.create_rectangle(
                min(ax0, ax1),
                min(ay0, ay1),
                max(ax0, ax1),
                max(ay0, ay1),
                fill="#334155",
                outline="#475569",
                width=1,
                tags="bg",
            )
            # Architectural building block
            bx0, by0 = self.w2s(sx * 20.0, sy * 20.0)
            bx1, by1 = self.w2s(sx * 54.0, sy * 48.0)
            c.create_rectangle(
                min(bx0, bx1),
                min(by0, by1),
                max(bx0, bx1),
                max(by0, by1),
                fill="#1e293b",
                outline="#334155",
                width=2,
                tags="bg",
            )
            rx0, ry0 = self.w2s(sx * 24.0, sy * 24.0)
            rx1, ry1 = self.w2s(sx * 50.0, sy * 44.0)
            c.create_rectangle(
                min(rx0, rx1),
                min(ry0, ry1),
                max(rx0, rx1),
                max(ry0, ry1),
                fill="#253349",
                outline="#3b4d68",
                width=1,
                tags="bg",
            )
            # Landscaped trees along corner parks
            for tx_m, ty_m in ((16.5, 32.0), (16.5, 48.0), (32.0, 16.5), (48.0, 16.5)):
                tx, ty = self.w2s(sx * tx_m, sy * ty_m)
                r = max(4.0, 2.5 * self.scale)
                c.create_oval(
                    tx - r, ty - r, tx + r, ty + r, fill="#1a472a", outline="#2e7d4b", width=1, tags="bg"
                )

        # Horizontal & vertical asphalt roads
        hx0, hy0 = self.w2s(-WORLD_HALF, -ROAD_HALF)
        hx1, hy1 = self.w2s(WORLD_HALF, ROAD_HALF)
        c.create_rectangle(hx0, hy0, hx1, hy1, fill="#242c37", outline="#475569", width=2, tags="bg")

        vx0, vy0 = self.w2s(-ROAD_HALF, -WORLD_HALF)
        vx1, vy1 = self.w2s(ROAD_HALF, WORLD_HALF)
        c.create_rectangle(vx0, vy0, vx1, vy1, fill="#242c37", outline="#475569", width=2, tags="bg")

        # Central intersection box
        ix0, iy0 = self.w2s(-ROAD_HALF, -ROAD_HALF)
        ix1, iy1 = self.w2s(ROAD_HALF, ROAD_HALF)
        c.create_rectangle(ix0, iy0, ix1, iy1, fill="#1e2530", outline="", tags="bg")

        # Subtle dashed guide box inside intersection
        gx0, gy0 = self.w2s(-ROAD_HALF + 0.6, -ROAD_HALF + 0.6)
        gx1, gy1 = self.w2s(ROAD_HALF - 0.6, ROAD_HALF - 0.6)
        c.create_rectangle(
            gx0, gy0, gx1, gy1, fill="", outline="#334155", dash=(6, 6), width=1, tags="bg"
        )

        # Markings per approach
        for app in CLOCKWISE_APPROACHES:
            dx, dy = APPROACH_DIR[app]
            rx, ry = APPROACH_RIGHT[app]

            def pt(u: float, r: float) -> Tuple[float, float]:
                return self.w2s(u * dx + r * rx, u * dy + r * ry)

            # Double yellow center divider on approach & exit
            for r_line in (-0.22, 0.22):
                p0 = pt(-WORLD_HALF, r_line)
                p1 = pt(-STOP_OFFSET, r_line)
                c.create_line(*p0, *p1, fill="#eab308", width=max(1, int(0.22 * self.scale)), tags="bg")

            # Dashed white lane divider between inner & outer incoming lanes (r = 4.9)
            lane_div_r = MEDIAN_HALF + LANE_W
            for u_dash in range(-int(WORLD_HALF) + 2, -int(STOP_OFFSET) - 2, 6):
                p0 = pt(float(u_dash), lane_div_r)
                p1 = pt(float(u_dash + 3.0), lane_div_r)
                c.create_line(*p0, *p1, fill="#cbd5e1", width=max(1, int(0.18 * self.scale)), tags="bg")
                # Also dashed divider on opposing exit lanes (r = -4.9)
                e0 = pt(float(u_dash), -lane_div_r)
                e1 = pt(float(u_dash + 3.0), -lane_div_r)
                c.create_line(*e0, *e1, fill="#94a3b8", width=max(1, int(0.15 * self.scale)), tags="bg")

            # Zebra crosswalk stripes across full road width
            stripe_w = max(2, int(0.85 * self.scale))
            for r_stripe in (-7.6, -5.4, -3.2, -1.1, 1.1, 3.2, 5.4, 7.6):
                c0 = pt(-CROSSWALK_END, r_stripe)
                c1 = pt(-CROSSWALK_START, r_stripe)
                c.create_line(*c0, *c1, fill="#cbd5e1", width=stripe_w, tags="bg")

            # Solid white stop bar across incoming lanes only (r from 0.5 to 9.1)
            sb0 = pt(-STOP_OFFSET, MEDIAN_HALF)
            sb1 = pt(-STOP_OFFSET, ROAD_HALF - 0.2)
            c.create_line(*sb0, *sb1, fill="#f8fafc", width=max(3, int(0.55 * self.scale)), tags="bg")

            # Painted lane arrows ahead of stop bar
            for lane_r, label in ((INNER_OFFSET, "↑↰"), (OUTER_OFFSET, "↑↱")):
                ax, ay = pt(-STOP_OFFSET - 6.0, lane_r)
                c.create_text(
                    ax,
                    ay,
                    text=label,
                    fill="#64748b",
                    font=("Segoe UI", max(8, int(2.2 * self.scale)), "bold"),
                    tags="bg",
                )

            # Inductive detector loop rectangle outline
            d_corners = [
                pt(-STOP_OFFSET - 1.2, MEDIAN_HALF + 0.5),
                pt(-STOP_OFFSET - 1.2, ROAD_HALF - 0.5),
                pt(-STOP_OFFSET - 9.0, ROAD_HALF - 0.5),
                pt(-STOP_OFFSET - 9.0, MEDIAN_HALF + 0.5),
            ]
            c.create_polygon(
                *[coord for xy in d_corners for coord in xy],
                fill="",
                outline="#3b4a5e",
                width=1,
                dash=(3, 3),
                tags="bg",
            )

            # Cardinal approach header label
            hx, hy = pt(-WORLD_HALF + 8.5, -13.0)
            c.create_text(
                hx,
                hy,
                text=app.value,
                fill="#94a3b8",
                font=("Segoe UI", max(9, int(2.3 * self.scale)), "bold"),
                tags="bg",
            )

        c.tag_lower("bg")

    def render(self, sim: TrafficSimulation) -> None:
        """Render dynamic signals, detector glows, vehicles, sirens, and HUD."""
        if not self._bg_built:
            self.rebuild_static()
        c = self.canvas
        c.delete("dyn")

        ctrl = sim.controller
        metrics = sim.last_approach_metrics
        flash_phase = int(sim.sim_time * 6.0) % 2  # 6 Hz alternating strobe

        # 1. Detector loop occupancy glow & Emergency Preemption corridor highlight
        for app in CLOCKWISE_APPROACHES:
            dx, dy = APPROACH_DIR[app]
            rx, ry = APPROACH_RIGHT[app]
            m = metrics.get(app)
            if m and m.queued_count > 0:
                pts = [
                    self.w2s((-STOP_OFFSET - 1.2) * dx + (MEDIAN_HALF + 0.5) * rx, (-STOP_OFFSET - 1.2) * dy + (MEDIAN_HALF + 0.5) * ry),
                    self.w2s((-STOP_OFFSET - 1.2) * dx + (ROAD_HALF - 0.5) * rx, (-STOP_OFFSET - 1.2) * dy + (ROAD_HALF - 0.5) * ry),
                    self.w2s((-STOP_OFFSET - 9.0) * dx + (ROAD_HALF - 0.5) * rx, (-STOP_OFFSET - 9.0) * dy + (ROAD_HALF - 0.5) * ry),
                    self.w2s((-STOP_OFFSET - 9.0) * dx + (MEDIAN_HALF + 0.5) * rx, (-STOP_OFFSET - 9.0) * dy + (MEDIAN_HALF + 0.5) * ry),
                ]
                c.create_polygon(
                    *[k for xy in pts for k in xy],
                    fill="",
                    outline="#38bdf8",
                    width=2,
                    tags="dyn",
                )

            if ctrl.emergency_active and ctrl.emergency_approach == app:
                strip_col = "#ef4444" if flash_phase == 0 else "#3b82f6"
                s_pts = [
                    self.w2s((-WORLD_HALF + 2.0) * dx + (ROAD_HALF + 0.3) * rx, (-WORLD_HALF + 2.0) * dy + (ROAD_HALF + 0.3) * ry),
                    self.w2s((-STOP_OFFSET) * dx + (ROAD_HALF + 0.3) * rx, (-STOP_OFFSET) * dy + (ROAD_HALF + 0.3) * ry),
                    self.w2s((-STOP_OFFSET) * dx + (ROAD_HALF + 1.2) * rx, (-STOP_OFFSET) * dy + (ROAD_HALF + 1.2) * ry),
                    self.w2s((-WORLD_HALF + 2.0) * dx + (ROAD_HALF + 1.2) * rx, (-WORLD_HALF + 2.0) * dy + (ROAD_HALF + 1.2) * ry),
                ]
                c.create_polygon(
                    *[k for xy in s_pts for k in xy],
                    fill=strip_col,
                    outline="",
                    tags="dyn",
                )

        # 2. Render vehicles (sorted with regular vehicles first, emergencies on top)
        ordered = sorted(sim.vehicles, key=lambda v: 1 if v.is_emergency else 0)
        for veh in ordered:
            self._draw_vehicle(veh, sim.sim_time, flash_phase)

        # 3. Render 3-aspect traffic signal heads + countdown pills + queue summary pills
        for app in CLOCKWISE_APPROACHES:
            self._draw_signal_head(app, sim)

        # 4. Top HUD banner overlay
        self._draw_hud(sim, flash_phase)

    def _draw_vehicle(self, veh: Vehicle, sim_time: float, flash_phase: int) -> None:
        c = self.canvas
        x, y, heading, _, _, _ = evaluate_pose(veh.approach, veh.lane, veh.turn, veh.s)
        if abs(x) > WORLD_HALF + 6.0 or abs(y) > WORLD_HALF + 6.0:
            return

        spec = veh.spec
        # Front bumper at (x, y); center is shifted backward by L/2 along heading
        cx = x - (spec.length * 0.5) * math.cos(heading)
        cy = y - (spec.length * 0.5) * math.sin(heading)
        hl = spec.length * 0.5
        hw = spec.width * 0.5

        def poly(pts: Iterable[Tuple[float, float]], fill: str, outline: str = "", width: int = 1) -> None:
            c.create_polygon(
                _rot_poly(cx, cy, heading, pts, self.scale, self.w2s),
                fill=fill,
                outline=outline,
                width=width,
                tags="dyn",
            )

        # Drop shadow
        sx_off = 0.25
        sy_off = 0.25
        c.create_polygon(
            _rot_poly(
                cx + sx_off,
                cy + sy_off,
                heading,
                [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)],
                self.scale,
                self.w2s,
            ),
            fill="#0b1017",
            outline="",
            tags="dyn",
        )

        # Expanding siren rings for emergencies
        if veh.is_emergency:
            px, py = self.w2s(cx, cy)
            pulse = (sim_time * 2.2) % 1.0
            r_px = (spec.length * 0.65 + pulse * 6.0) * self.scale
            ring_col = "#ef4444" if flash_phase == 0 else "#60a5fa"
            c.create_oval(
                px - r_px,
                py - r_px,
                px + r_px,
                py + r_px,
                fill="",
                outline=ring_col,
                width=2,
                tags="dyn",
            )

        if veh.vtype == VehicleType.CAR:
            chamfer = 0.32
            poly(
                [
                    (hl - chamfer, -hw),
                    (hl, -hw + chamfer),
                    (hl, hw - chamfer),
                    (hl - chamfer, hw),
                    (-hl + 0.15, hw),
                    (-hl, hw - 0.15),
                    (-hl, -hw + 0.15),
                    (-hl + 0.15, -hw),
                ],
                fill=veh.color,
                outline="#0f172a",
                width=1,
            )
            # Windshield & rear glass
            poly(
                [(hl * 0.42, -hw * 0.78), (hl * 0.42, hw * 0.78), (-hl * 0.45, hw * 0.74), (-hl * 0.45, -hw * 0.74)],
                fill="#0f172a",
            )
            # Roof panel
            poly(
                [(hl * 0.12, -hw * 0.64), (hl * 0.12, hw * 0.64), (-hl * 0.28, hw * 0.62), (-hl * 0.28, -hw * 0.62)],
                fill=veh.color,
            )

        elif veh.vtype == VehicleType.SCOOTER:
            # Compact scooter body + leg shield + rider helmet
            poly(
                [
                    (hl, -hw * 0.45),
                    (hl, hw * 0.45),
                    (hl * 0.35, hw * 0.95),
                    (-hl * 0.75, hw * 0.85),
                    (-hl, hw * 0.45),
                    (-hl, -hw * 0.45),
                    (-hl * 0.75, -hw * 0.85),
                    (hl * 0.35, -hw * 0.95),
                ],
                fill=veh.color,
                outline="#0f172a",
                width=1,
            )
            # Rider helmet
            hx, hy = self.w2s(cx - 0.1 * math.cos(heading), cy - 0.1 * math.sin(heading))
            hr = max(2.5, 0.38 * self.scale)
            c.create_oval(
                hx - hr, hy - hr, hx + hr, hy + hr, fill="#f8fafc", outline="#0f172a", width=1, tags="dyn"
            )

        elif veh.vtype == VehicleType.BIKE:
            # Narrow motorcycle silhouette + wide handlebars + dark helmet
            poly(
                [
                    (hl, -hw * 0.32),
                    (hl, hw * 0.32),
                    (-hl, hw * 0.38),
                    (-hl, -hw * 0.38),
                ],
                fill=veh.color,
                outline="#0f172a",
                width=1,
            )
            # Handlebars
            poly(
                [(hl * 0.55, -hw * 1.15), (hl * 0.65, -hw * 1.15), (hl * 0.65, hw * 1.15), (hl * 0.55, hw * 1.15)],
                fill="#cbd5e1",
            )
            hx, hy = self.w2s(cx - 0.08 * math.cos(heading), cy - 0.08 * math.sin(heading))
            hr = max(2.5, 0.36 * self.scale)
            c.create_oval(
                hx - hr, hy - hr, hx + hr, hy + hr, fill="#111827", outline=veh.color, width=1, tags="dyn"
            )

        elif veh.vtype == VehicleType.HEAVY:
            if veh.variant == "bus":
                poly(
                    [(hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)],
                    fill=veh.color,
                    outline="#0f172a",
                    width=1,
                )
                # Panoramic windshield
                poly(
                    [(hl - 0.15, -hw * 0.85), (hl - 0.15, hw * 0.85), (hl - 0.9, hw * 0.85), (hl - 0.9, -hw * 0.85)],
                    fill="#0f172a",
                )
                # Roof AC units
                for x_ac in (0.8, -1.6):
                    poly(
                        [(x_ac + 0.6, -hw * 0.55), (x_ac + 0.6, hw * 0.55), (x_ac - 0.6, hw * 0.55), (x_ac - 0.6, -hw * 0.55)],
                        fill="#e2e8f0",
                    )
            else:
                # Cab + Cargo box
                cab_split = hl - 2.3
                poly(
                    [(cab_split - 0.2, -hw), (cab_split - 0.2, hw), (-hl, hw), (-hl, -hw)],
                    fill="#e2e8f0",
                    outline="#334155",
                    width=1,
                )
                poly(
                    [(hl, -hw * 0.92), (hl, hw * 0.92), (cab_split, hw * 0.92), (cab_split, -hw * 0.92)],
                    fill=veh.color,
                    outline="#0f172a",
                    width=1,
                )
                poly(
                    [(hl - 0.15, -hw * 0.78), (hl - 0.15, hw * 0.78), (hl - 0.85, hw * 0.78), (hl - 0.85, -hw * 0.78)],
                    fill="#0f172a",
                )

        elif veh.vtype == VehicleType.AMBULANCE:
            poly(
                [(hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)],
                fill="#f8fafc",
                outline="#991b1b",
                width=2,
            )
            # Red stripes & windshield
            poly(
                [(hl - 0.15, -hw * 0.82), (hl - 0.15, hw * 0.82), (hl - 0.95, hw * 0.82), (hl - 0.95, -hw * 0.82)],
                fill="#0f172a",
            )
            # Red medical cross on roof
            poly(
                [(0.3, -0.75), (0.3, 0.75), (-0.7, 0.75), (-0.7, -0.75)],
                fill="#ef4444",
            )
            poly(
                [(0.65, -0.30), (0.65, 0.30), (-1.05, 0.30), (-1.05, -0.30)],
                fill="#ef4444",
            )
            # Flashing Red/Blue lightbar
            left_col = "#ef4444" if flash_phase == 0 else "#3b82f6"
            right_col = "#3b82f6" if flash_phase == 0 else "#ef4444"
            poly([(hl - 1.15, -hw * 0.8), (hl - 1.15, 0.0), (hl - 1.55, 0.0), (hl - 1.55, -hw * 0.8)], fill=left_col)
            poly([(hl - 1.15, 0.0), (hl - 1.15, hw * 0.8), (hl - 1.55, hw * 0.8), (hl - 1.55, 0.0)], fill=right_col)

        elif veh.vtype == VehicleType.FIRE_TRUCK:
            poly(
                [(hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)],
                fill="#dc2626",
                outline="#7f1d1d",
                width=2,
            )
            # Windshield
            poly(
                [(hl - 0.15, -hw * 0.84), (hl - 0.15, hw * 0.84), (hl - 0.95, hw * 0.84), (hl - 0.95, -hw * 0.84)],
                fill="#0f172a",
            )
            # Silver extension ladder along roof
            poly(
                [(hl - 2.0, -hw * 0.42), (hl - 2.0, hw * 0.42), (-hl + 0.4, hw * 0.42), (-hl + 0.4, -hw * 0.42)],
                fill="#cbd5e1",
                outline="#475569",
                width=1,
            )
            # Flashing Red/Amber lightbar
            left_col = "#fbbf24" if flash_phase == 0 else "#ef4444"
            right_col = "#ef4444" if flash_phase == 0 else "#fbbf24"
            poly([(hl - 1.15, -hw * 0.82), (hl - 1.15, 0.0), (hl - 1.6, 0.0), (hl - 1.6, -hw * 0.82)], fill=left_col)
            poly([(hl - 1.15, 0.0), (hl - 1.15, hw * 0.82), (hl - 1.6, hw * 0.82), (hl - 1.6, 0.0)], fill=right_col)

        # Headlights
        poly([(hl, -hw * 0.72), (hl, -hw * 0.42), (hl - 0.18, -hw * 0.42), (hl - 0.18, -hw * 0.72)], fill="#fef08a")
        poly([(hl, hw * 0.42), (hl, hw * 0.72), (hl - 0.18, hw * 0.72), (hl - 0.18, hw * 0.42)], fill="#fef08a")

        # Brake lights
        brake_col = "#ff2424" if veh.braking else "#4c1111"
        poly([(-hl + 0.18, -hw * 0.76), (-hl + 0.18, -hw * 0.40), (-hl, -hw * 0.40), (-hl, -hw * 0.76)], fill=brake_col)
        poly([(-hl + 0.18, hw * 0.40), (-hl + 0.18, hw * 0.76), (-hl, hw * 0.76), (-hl, hw * 0.40)], fill=brake_col)

        # Blinking amber turn signal when turning
        if veh.turn != TurnType.STRAIGHT and int(sim_time * 4.0) % 2 == 0:
            side = -1.0 if veh.turn == TurnType.LEFT else 1.0
            poly(
                [(hl - 0.1, side * hw * 0.78), (hl - 0.1, side * hw * 1.02), (hl - 0.42, side * hw * 1.02), (hl - 0.42, side * hw * 0.78)],
                fill="#f59e0b",
            )

    def _draw_signal_head(self, app: Approach, sim: TrafficSimulation) -> None:
        c = self.canvas
        ctrl = sim.controller
        dx, dy = APPROACH_DIR[app]
        rx, ry = APPROACH_RIGHT[app]

        # Place signal head on right sidewalk corner near stop bar
        sx, sy = self.w2s(
            (-STOP_OFFSET + 1.0) * dx + (ROAD_HALF + 3.2) * rx,
            (-STOP_OFFSET + 1.0) * dy + (ROAD_HALF + 3.2) * ry,
        )

        box_w = max(14.0, 2.5 * self.scale)
        box_h = max(36.0, 6.4 * self.scale)
        c.create_rectangle(
            sx - box_w * 0.5,
            sy - box_h * 0.5,
            sx + box_w * 0.5,
            sy + box_h * 0.5,
            fill="#0f172a",
            outline="#64748b",
            width=2,
            tags="dyn",
        )

        color = ctrl.get_signal_color(app)
        lenses = [
            (SignalColor.RED, -0.30, "#ef4444", "#450a0a"),
            (SignalColor.YELLOW, 0.0, "#facc15", "#422006"),
            (SignalColor.GREEN, 0.30, "#22c55e", "#052e16"),
        ]
        lr = max(4.0, 0.85 * self.scale)
        for lens_col, y_frac, on_hex, off_hex in lenses:
            ly = sy + y_frac * box_h
            lit = color == lens_col
            if lit:
                c.create_oval(
                    sx - lr * 1.5, ly - lr * 1.5, sx + lr * 1.5, ly + lr * 1.5,
                    fill="",
                    outline=on_hex,
                    width=2,
                    tags="dyn",
                )
            c.create_oval(
                sx - lr, ly - lr, sx + lr, ly + lr,
                fill=on_hex if lit else off_hex,
                outline="#1e293b",
                width=1,
                tags="dyn",
            )

        # Countdown badge next to active signal
        if app == ctrl.active_approach:
            rem = ctrl.get_countdown(app)
            badge_col = "#22c55e" if color == SignalColor.GREEN else ("#facc15" if color == SignalColor.YELLOW else "#ef4444")
            c.create_rectangle(
                sx - 18,
                sy + box_h * 0.5 + 3,
                sx + 18,
                sy + box_h * 0.5 + 20,
                fill="#0f172a",
                outline=badge_col,
                width=1,
                tags="dyn",
            )
            c.create_text(
                sx,
                sy + box_h * 0.5 + 11.5,
                text=f"{rem:0.0f}s",
                fill=badge_col,
                font=("Segoe UI", 8, "bold"),
                tags="dyn",
            )

        # Compact floating queue & wait pill near approach edge
        m = sim.last_approach_metrics.get(app)
        if m is not None:
            px, py = self.w2s(
                (-WORLD_HALF + 19.0) * dx + (ROAD_HALF + 4.4) * rx,
                (-WORLD_HALF + 19.0) * dy + (ROAD_HALF + 4.4) * ry,
            )
            pill_border = "#ef4444" if m.emergency_count > 0 else ("#f59e0b" if m.max_wait >= sim.signal_config.w_max * 0.78 else "#334155")
            c.create_rectangle(
                px - 44, py - 10, px + 44, py + 10, fill="#0f172a", outline=pill_border, width=1, tags="dyn"
            )
            c.create_text(
                px,
                py,
                text=f"Q:{m.queued_count} | W:{m.max_wait:0.0f}s",
                fill="#e2e8f0",
                font=("Segoe UI", 8, "bold"),
                tags="dyn",
            )

    def _draw_hud(self, sim: TrafficSimulation, flash_phase: int) -> None:
        c = self.canvas
        ctrl = sim.controller
        policy_txt = "ADAPTIVE" if ctrl.policy == ControlPolicy.ADAPTIVE else "FIXED-TIME"
        policy_col = "#10b981" if ctrl.policy == ControlPolicy.ADAPTIVE else "#38bdf8"

        banner_w = min(self.width - 24, 620)
        x0 = (self.width - banner_w) * 0.5
        y0 = 8
        c.create_rectangle(
            x0, y0, x0 + banner_w, y0 + 30, fill="#0f172a", outline="#334155", width=1, tags="dyn"
        )
        # Policy pill
        c.create_rectangle(x0 + 6, y0 + 5, x0 + 98, y0 + 25, fill=policy_col, outline="", tags="dyn")
        c.create_text(
            x0 + 52, y0 + 15, text=policy_txt, fill="#091017", font=("Segoe UI", 8, "bold"), tags="dyn"
        )
        # Active phase + reason
        rem = ctrl.get_countdown(ctrl.active_approach)
        phase_str = f"{ctrl.active_approach.value} {ctrl.phase_state.value} ({rem:0.1f}s)  |  {ctrl.reason}"
        c.create_text(
            x0 + 108,
            y0 + 15,
            anchor="w",
            text=phase_str,
            fill="#f1f5f9",
            font=("Segoe UI", 9, "bold"),
            tags="dyn",
        )

        # Prominent flashing alert banner for Emergency Preemption or Max-Wait Override
        if ctrl.emergency_active:
            acol = "#dc2626" if flash_phase == 0 else "#991b1b"
            c.create_rectangle(
                x0 + 60, y0 + 34, x0 + banner_w - 60, y0 + 56, fill=acol, outline="#fca5a5", width=1, tags="dyn"
            )
            c.create_text(
                self.width * 0.5,
                y0 + 45,
                text=f"EMERGENCY PRIORITY ACTIVE: {ctrl.emergency_type.upper()} ON {ctrl.emergency_approach.value}",
                fill="#ffffff",
                font=("Segoe UI", 9, "bold"),
                tags="dyn",
            )
        elif ctrl.starvation_active and ctrl.starvation_approach is not None:
            c.create_rectangle(
                x0 + 80, y0 + 34, x0 + banner_w - 80, y0 + 56, fill="#b45309", outline="#fcd34d", width=1, tags="dyn"
            )
            c.create_text(
                self.width * 0.5,
                y0 + 45,
                text=f"MAX WAIT INTERVAL ENFORCED -> SERVING {ctrl.starvation_approach.value}",
                fill="#ffffff",
                font=("Segoe UI", 9, "bold"),
                tags="dyn",
            )
