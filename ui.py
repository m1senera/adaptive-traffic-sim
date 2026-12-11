"""Interactive Tkinter dashboard and policy comparison charts."""

from __future__ import annotations

import random
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

from comparison import (
    PolicyComparisonResult,
    export_comparison_csv,
    run_all_scenarios_benchmark,
    run_policy_comparison,
)
from datasets import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODAL_MIX,
    load_custom_counts_csv,
    load_scenarios_from_csv,
)
from models import (
    CLOCKWISE_APPROACHES,
    VEHICLE_SPECS,
    Approach,
    ControlPolicy,
    ScenarioPreset,
    SignalColor,
    SignalConfig,
    VehicleType,
)
from renderer import IntersectionRenderer
from simulation import TrafficSimulation

# Dark slate theme palette
BG_ROOT = "#0f172a"
BG_CARD = "#1e293b"
BG_INPUT = "#0f172a"
BORDER_CARD = "#334155"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_GREEN = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"


class ComparisonDialog(tk.Toplevel):
    """Modal/independent dashboard comparing Fixed vs Adaptive policies."""

    def __init__(
        self,
        parent: tk.Misc,
        counts: Dict[Approach, int],
        modal_mix: Dict[VehicleType, float],
        signal_config: SignalConfig,
        scenarios: List[ScenarioPreset],
    ) -> None:
        super().__init__(parent)
        self.title("Fixed vs Adaptive Policy Comparison")
        self.configure(bg=BG_ROOT)
        self.geometry("1020x740")
        self.minsize(880, 620)

        self.counts = dict(counts)
        self.modal_mix = dict(modal_mix)
        self.signal_config = signal_config
        self.scenarios = list(scenarios)
        self.result: PolicyComparisonResult = run_policy_comparison(
            counts=self.counts,
            modal_mix=self.modal_mix,
            signal_config=self.signal_config,
            duration=240.0,
            seed=42,
            include_emergencies=True,
        )

        self._build_ui()
        self.render_charts()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg=BG_ROOT, padx=14, pady=10)
        top.pack(fill="x")

        title_lbl = tk.Label(
            top,
            text="Policy Performance Comparison (240s Identical Traffic Stream)",
            bg=BG_ROOT,
            fg=FG_TEXT,
            font=("Segoe UI", 13, "bold"),
        )
        title_lbl.pack(side="left")

        btn_frame = tk.Frame(top, bg=BG_ROOT)
        btn_frame.pack(side="right")

        self.bench_btn = tk.Button(
            btn_frame,
            text="Benchmark All 5 Scenarios",
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            padx=10,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=self._run_all_scenarios,
        )
        self.bench_btn.pack(side="left", padx=(0, 8))

        self.export_btn = tk.Button(
            btn_frame,
            text="Export Report (CSV)",
            bg=ACCENT_GREEN,
            fg="#052e16",
            activebackground="#059669",
            activeforeground="#ffffff",
            relief="flat",
            padx=10,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=self._export_csv,
        )
        self.export_btn.pack(side="left")

        # KPI summary cards
        kpi_row = tk.Frame(self, bg=BG_ROOT, padx=14)
        kpi_row.pack(fill="x", pady=(0, 10))
        for i in range(4):
            kpi_row.columnconfigure(i, weight=1)

        r = self.result
        cards = [
            (
                "Avg Waiting Time",
                f"Fixed: {r.fixed.avg_wait:.1f}s  |  Adaptive: {r.adaptive.avg_wait:.1f}s",
                f"{r.avg_wait_reduction_pct:+.1f}% vs Fixed",
                ACCENT_GREEN if r.adaptive.avg_wait <= r.fixed.avg_wait else ACCENT_AMBER,
            ),
            (
                "Max Waiting Time",
                f"Fixed: {r.fixed.max_wait:.1f}s  |  Adaptive: {r.adaptive.max_wait:.1f}s",
                f"Cap W_max = {r.w_max:.0f}s  ({r.max_wait_reduction_pct:+.1f}%)",
                ACCENT_GREEN if r.adaptive.max_wait <= r.w_max + 2.0 else ACCENT_AMBER,
            ),
            (
                "Emergency Avg Wait",
                f"Fixed: {r.fixed.emergency_avg_wait:.1f}s  |  Adaptive: {r.adaptive.emergency_avg_wait:.1f}s",
                f"{r.emergency_wait_reduction_pct:+.1f}% Faster Clearance",
                ACCENT_GREEN,
            ),
            (
                "Vehicles Cleared",
                f"Fixed: {r.fixed.throughput}  |  Adaptive: {r.adaptive.throughput}",
                f"{r.throughput_delta_pct:+.1f}% Throughput  |  Violations: {r.fixed.w_max_violations} vs {r.adaptive.w_max_violations}",
                ACCENT_BLUE,
            ),
        ]

        for idx, (title, main_txt, sub_txt, col) in enumerate(cards):
            card = tk.Frame(
                kpi_row,
                bg=BG_CARD,
                highlightbackground=BORDER_CARD,
                highlightthickness=1,
                padx=10,
                pady=8,
            )
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            tk.Label(card, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
            tk.Label(card, text=main_txt, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(2, 2))
            tk.Label(card, text=sub_txt, bg=BG_CARD, fg=col, font=("Segoe UI", 8, "bold")).pack(anchor="w")

        # Charts row
        charts_row = tk.Frame(self, bg=BG_ROOT, padx=14)
        charts_row.pack(fill="both", expand=True, pady=(0, 8))
        charts_row.columnconfigure(0, weight=1)
        charts_row.columnconfigure(1, weight=1)
        charts_row.rowconfigure(0, weight=1)

        self.bar_canvas = tk.Canvas(
            charts_row,
            bg=BG_CARD,
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
            height=290,
        )
        self.bar_canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.bar_canvas.bind("<Configure>", lambda _e: self.render_charts(), add="+")

        self.line_canvas = tk.Canvas(
            charts_row,
            bg=BG_CARD,
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
            height=290,
        )
        self.line_canvas.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.line_canvas.bind("<Configure>", lambda _e: self.render_charts(), add="+")

        # Multi-scenario benchmark table area
        self.table_frame = tk.Frame(
            self, bg=BG_CARD, highlightbackground=BORDER_CARD, highlightthickness=1, padx=10, pady=8
        )
        self.table_frame.pack(fill="x", padx=14, pady=(0, 12))
        self.table_lbl = tk.Label(
            self.table_frame,
            text="Click 'Benchmark All 5 Scenarios' above to evaluate Fixed vs Adaptive across all synthetic traffic scenarios.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
            justify="left",
            anchor="w",
        )
        self.table_lbl.pack(fill="x")

    def render_charts(self) -> None:
        self._draw_bar_chart()
        self._draw_line_chart()

    def _draw_bar_chart(self) -> None:
        c = self.bar_canvas
        c.delete("all")
        w = max(300, c.winfo_width() or 460)
        h = max(220, c.winfo_height() or 290)

        c.create_text(
            14, 14, anchor="w", text="Average Wait by Approach (Fixed vs Adaptive)",
            fill=FG_TEXT, font=("Segoe UI", 10, "bold")
        )
        # Legend
        c.create_rectangle(w - 170, 10, w - 158, 22, fill="#64748b", outline="")
        c.create_text(w - 154, 16, anchor="w", text="Fixed", fill=FG_MUTED, font=("Segoe UI", 8))
        c.create_rectangle(w - 102, 10, w - 90, 22, fill=ACCENT_GREEN, outline="")
        c.create_text(w - 86, 16, anchor="w", text="Adaptive", fill=FG_MUTED, font=("Segoe UI", 8))

        pad_l, pad_r, pad_t, pad_b = 46, 20, 42, 36
        plot_w = max(80, w - pad_l - pad_r)
        plot_h = max(80, h - pad_t - pad_b)

        vals = [
            self.result.fixed.per_approach_avg_wait[a] for a in CLOCKWISE_APPROACHES
        ] + [
            self.result.adaptive.per_approach_avg_wait[a] for a in CLOCKWISE_APPROACHES
        ]
        y_max = max(20.0, max(vals, default=20.0) * 1.2)

        # Horizontal gridlines
        for i in range(5):
            frac = i / 4.0
            y = pad_t + plot_h * (1.0 - frac)
            val = y_max * frac
            c.create_line(pad_l, y, pad_l + plot_w, y, fill="#293548", width=1)
            c.create_text(pad_l - 6, y, anchor="e", text=f"{val:.0f}s", fill=FG_MUTED, font=("Segoe UI", 8))

        # Grouped bars
        group_w = plot_w / 4.0
        bar_w = min(32.0, group_w * 0.28)
        for idx, app in enumerate(CLOCKWISE_APPROACHES):
            gx = pad_l + group_w * (idx + 0.5)
            f_val = self.result.fixed.per_approach_avg_wait[app]
            a_val = self.result.adaptive.per_approach_avg_wait[app]

            f_h = (f_val / y_max) * plot_h
            a_h = (a_val / y_max) * plot_h

            # Fixed bar
            c.create_rectangle(
                gx - bar_w - 3, pad_t + plot_h - f_h, gx - 3, pad_t + plot_h,
                fill="#64748b", outline=""
            )
            c.create_text(
                gx - bar_w * 0.5 - 3, pad_t + plot_h - f_h - 8,
                text=f"{f_val:.1f}", fill="#cbd5e1", font=("Segoe UI", 8)
            )
            # Adaptive bar
            c.create_rectangle(
                gx + 3, pad_t + plot_h - a_h, gx + bar_w + 3, pad_t + plot_h,
                fill=ACCENT_GREEN, outline=""
            )
            c.create_text(
                gx + bar_w * 0.5 + 3, pad_t + plot_h - a_h - 8,
                text=f"{a_val:.1f}", fill="#a7f3d0", font=("Segoe UI", 8, "bold")
            )
            c.create_text(
                gx, pad_t + plot_h + 14, text=app.value, fill=FG_TEXT, font=("Segoe UI", 8, "bold")
            )

    def _draw_line_chart(self) -> None:
        c = self.line_canvas
        c.delete("all")
        w = max(300, c.winfo_width() or 460)
        h = max(220, c.winfo_height() or 290)

        c.create_text(
            14, 14, anchor="w", text="Waiting Time Trajectory (0–240s)",
            fill=FG_TEXT, font=("Segoe UI", 10, "bold")
        )
        # Legend
        c.create_line(w - 235, 16, w - 218, 16, fill="#94a3b8", width=2)
        c.create_text(w - 214, 16, anchor="w", text="Fixed Avg", fill=FG_MUTED, font=("Segoe UI", 8))
        c.create_line(w - 155, 16, w - 138, 16, fill=ACCENT_GREEN, width=2)
        c.create_text(w - 134, 16, anchor="w", text="Adap Avg", fill=FG_MUTED, font=("Segoe UI", 8))
        c.create_line(w - 75, 16, w - 58, 16, fill=ACCENT_AMBER, width=2)
        c.create_text(w - 54, 16, anchor="w", text="Adap Max", fill=FG_MUTED, font=("Segoe UI", 8))

        pad_l, pad_r, pad_t, pad_b = 46, 20, 42, 36
        plot_w = max(80, w - pad_l - pad_r)
        plot_h = max(80, h - pad_t - pad_b)

        ts = self.result.fixed.series_t
        if not ts:
            return
        t_max = max(ts[-1], 1.0)
        all_y = (
            self.result.fixed.series_avg_wait
            + self.result.adaptive.series_avg_wait
            + self.result.adaptive.series_max_wait
            + [self.result.w_max]
        )
        y_max = max(self.result.w_max * 1.15, max(all_y, default=50.0) * 1.1)

        for i in range(5):
            frac = i / 4.0
            y = pad_t + plot_h * (1.0 - frac)
            c.create_line(pad_l, y, pad_l + plot_w, y, fill="#293548", width=1)
            c.create_text(pad_l - 6, y, anchor="e", text=f"{y_max * frac:.0f}s", fill=FG_MUTED, font=("Segoe UI", 8))

        # Dashed W_max threshold line
        y_wmax = pad_t + plot_h * (1.0 - self.result.w_max / y_max)
        c.create_line(pad_l, y_wmax, pad_l + plot_w, y_wmax, fill=ACCENT_RED, dash=(5, 4), width=1)
        c.create_text(
            pad_l + 6, y_wmax - 8, anchor="w",
            text=f"W_max ({self.result.w_max:.0f}s)", fill="#fca5a5", font=("Segoe UI", 8, "bold")
        )

        def draw_series(vals: List[float], color: str, width: int = 2) -> None:
            pts: List[float] = []
            for t_val, y_val in zip(ts, vals):
                px = pad_l + (t_val / t_max) * plot_w
                py = pad_t + plot_h * (1.0 - y_val / y_max)
                pts.extend([px, py])
            if len(pts) >= 4:
                c.create_line(*pts, fill=color, width=width, smooth=True)

        draw_series(self.result.fixed.series_avg_wait, "#94a3b8", 2)
        draw_series(self.result.adaptive.series_avg_wait, ACCENT_GREEN, 2)
        draw_series(self.result.adaptive.series_max_wait, ACCENT_AMBER, 2)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            px = pad_l + frac * plot_w
            c.create_text(px, pad_t + plot_h + 14, text=f"{t_max * frac:.0f}s", fill=FG_MUTED, font=("Segoe UI", 8))

    def _run_all_scenarios(self) -> None:
        self.bench_btn.config(state="disabled", text="Running...")
        self.update_idletasks()
        results = run_all_scenarios_benchmark(
            self.scenarios, signal_config=self.signal_config, duration=240.0
        )
        lines = [
            f"{'Scenario':<34} | {'Fixed Avg':>9} | {'Adap Avg':>9} | {'Saved':>7} | {'Fixed Max':>9} | {'Adap Max':>9} | {'Emerg (F/A)':>13}"
        ]
        lines.append("-" * 104)
        for name, res in results:
            lines.append(
                f"{name[:34]:<34} | {res.fixed.avg_wait:>8.1f}s | {res.adaptive.avg_wait:>8.1f}s | "
                f"{res.avg_wait_reduction_pct:>+6.1f}% | {res.fixed.max_wait:>8.1f}s | {res.adaptive.max_wait:>8.1f}s | "
                f"{res.fixed.emergency_avg_wait:>5.1f}s/{res.adaptive.emergency_avg_wait:>5.1f}s"
            )
        self.table_lbl.config(
            text="\n".join(lines),
            fg=FG_TEXT,
            font=("Consolas", 8),
        )
        self.bench_btn.config(state="normal", text="Benchmark All 5 Scenarios")

    def _export_csv(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Export Comparison Report",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="policy_comparison_report.csv",
        )
        if path:
            out = export_comparison_csv(self.result, path)
            messagebox.showinfo("Export Complete", f"Saved comparison report to:\n{out}", parent=self)


class TrafficSimApp(tk.Tk):
    """Main interactive GUI for PS03 Adaptive Traffic Signal Management."""

    def __init__(self, initial_scenario: Optional[str] = None) -> None:
        super().__init__()
        self.title("PS03 - Adaptive Traffic Signal Management")
        self.geometry("1260x830")
        self.minsize(1040, 680)
        self.configure(bg=BG_ROOT)

        self.scenarios: List[ScenarioPreset] = load_scenarios_from_csv(DEFAULT_DATASET_PATH)
        selected = self.scenarios[0]
        if initial_scenario:
            for sc in self.scenarios:
                if initial_scenario.lower() in sc.name.lower():
                    selected = sc
                    break

        self.signal_config = SignalConfig()
        self.sim = TrafficSimulation(
            signal_config=self.signal_config,
            policy=ControlPolicy.ADAPTIVE,
            seed=42,
            auto_spawn=True,
            counts=selected.counts,
            modal_mix=selected.modal_mix,
        )
        self.sim.apply_vehicle_counts(selected.counts, selected.modal_mix, seed_initial=True)

        # Playback state
        self.paused: bool = False
        self.speed_mult: float = 1.0
        self.phys_dt: float = 0.05
        self._accum: float = 0.0
        self._last_wall: float = time.perf_counter()
        self._after_id: Optional[str] = None
        self._frame_count: int = 0

        # Tk variables
        self.dispatch_app_var = tk.StringVar(value=Approach.NORTH.value)
        self.burst_var = tk.IntVar(value=1)
        self.policy_var = tk.StringVar(value=ControlPolicy.ADAPTIVE.value)
        self.auto_spawn_var = tk.BooleanVar(value=True)
        self.scenario_var = tk.StringVar(value=selected.name)

        self.count_vars: Dict[Approach, tk.IntVar] = {
            app: tk.IntVar(value=selected.counts[app]) for app in CLOCKWISE_APPROACHES
        }
        self.g_min_var = tk.DoubleVar(value=self.signal_config.g_min)
        self.g_max_var = tk.DoubleVar(value=self.signal_config.g_max)
        self.w_max_var = tk.DoubleVar(value=self.signal_config.w_max)
        self.t_fixed_var = tk.DoubleVar(value=self.signal_config.t_fixed_green)

        self._build_layout()
        self.renderer = IntersectionRenderer(self.canvas)
        self._update_telemetry()
        self._after_id = self.after(20, self._tick)

    def _build_layout(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CARD,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )

        main = tk.Frame(self, bg=BG_ROOT)
        main.pack(fill="both", expand=True)

        # Left pane: Intersection Canvas + Legend bar
        left_pane = tk.Frame(main, bg=BG_ROOT, padx=10, pady=10)
        left_pane.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(
            left_pane,
            bg="#111b16",
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
        )
        self.canvas.pack(fill="both", expand=True)

        legend = tk.Frame(
            left_pane,
            bg=BG_CARD,
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
            padx=10,
            pady=6,
        )
        legend.pack(fill="x", pady=(8, 0))
        legend_items = [
            ("#3b82f6", "Car"),
            ("#2dd4bf", "Scooter"),
            ("#f97316", "Bike"),
            ("#d97706", "Heavy (Truck/Bus)"),
            ("#f8fafc", "Ambulance (P1)"),
            ("#dc2626", "Fire Truck (P2)"),
        ]
        for col, txt in legend_items:
            sw = tk.Frame(legend, bg=col, width=12, height=12)
            sw.pack(side="left", padx=(0, 4))
            tk.Label(legend, text=txt, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(
                side="left", padx=(0, 12)
            )
        tk.Label(
            legend,
            text="Start-up Wave: Lead moves first -> following cars react in cascade",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "italic"),
        ).pack(side="right")

        # Right pane: Fixed-width scrollable control side panel
        right_outer = tk.Frame(main, bg=BG_ROOT, width=410)
        right_outer.pack(side="right", fill="y", padx=(0, 10), pady=10)
        right_outer.pack_propagate(False)

        side_scroll = tk.Canvas(right_outer, bg=BG_ROOT, highlightthickness=0)
        vbar = tk.Scrollbar(right_outer, orient="vertical", command=side_scroll.yview)
        self.side_inner = tk.Frame(side_scroll, bg=BG_ROOT)

        self.side_inner.bind(
            "<Configure>",
            lambda _e: side_scroll.configure(scrollregion=side_scroll.bbox("all")),
        )
        win_id = side_scroll.create_window((0, 0), window=self.side_inner, anchor="nw")
        side_scroll.bind(
            "<Configure>",
            lambda e: side_scroll.itemconfigure(win_id, width=e.width),
        )
        side_scroll.configure(yscrollcommand=vbar.set)
        side_scroll.pack(side="left", fill="both", expand=True)
        vbar.pack(side="right", fill="y")

        # Enable mousewheel scrolling on side panel
        def _on_wheel(event: tk.Event) -> None:
            side_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")

        side_scroll.bind("<Enter>", lambda _e: side_scroll.bind_all("<MouseWheel>", _on_wheel))
        side_scroll.bind("<Leave>", lambda _e: side_scroll.unbind_all("<MouseWheel>"))

        self._build_dispatch_card()
        self._build_policy_card()
        self._build_counts_card()
        self._build_telemetry_card()
        self._build_comparison_card()

    def _make_card(self, title: str) -> tk.Frame:
        card = tk.Frame(
            self.side_inner,
            bg=BG_CARD,
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
            padx=10,
            pady=8,
        )
        card.pack(fill="x", pady=(0, 8))
        tk.Label(
            card,
            text=title,
            bg=BG_CARD,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        return card

    def _build_dispatch_card(self) -> None:
        card = self._make_card("DISPATCH VEHICLES (QUICK SEND)")

        # Approach selector pills
        app_row = tk.Frame(card, bg=BG_CARD)
        app_row.pack(fill="x", pady=(0, 6))
        self.app_buttons: Dict[str, tk.Button] = {}
        for label, val in [
            ("North", Approach.NORTH.value),
            ("East", Approach.EAST.value),
            ("South", Approach.SOUTH.value),
            ("West", Approach.WEST.value),
            ("Random", "RANDOM"),
        ]:
            btn = tk.Button(
                app_row,
                text=label,
                relief="flat",
                padx=6,
                pady=3,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                command=lambda v=val: self._select_dispatch_app(v),
            )
            btn.pack(side="left", expand=True, fill="x", padx=2)
            self.app_buttons[val] = btn

        # Burst count selector
        burst_row = tk.Frame(card, bg=BG_CARD)
        burst_row.pack(fill="x", pady=(0, 6))
        tk.Label(burst_row, text="Burst:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(
            side="left", padx=(0, 6)
        )
        self.burst_buttons: Dict[int, tk.Button] = {}
        for n in (1, 3, 5):
            b = tk.Button(
                burst_row,
                text=f"x{n}",
                relief="flat",
                padx=8,
                pady=2,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                command=lambda cnt=n: self._select_burst(cnt),
            )
            b.pack(side="left", padx=2)
            self.burst_buttons[n] = b

        self._refresh_dispatch_pills()

        # Emergency dispatch buttons
        self.btn_send_ambulance = tk.Button(
            card,
            text="[+] SEND AMBULANCE  (Emergency Priority)",
            bg="#dc2626",
            fg="#ffffff",
            activebackground="#b91c1c",
            activeforeground="#ffffff",
            relief="flat",
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=lambda: self.dispatch_vehicle(VehicleType.AMBULANCE),
        )
        self.btn_send_ambulance.pack(fill="x", pady=(0, 4))

        self.btn_send_fire = tk.Button(
            card,
            text="[!] SEND FIRE TRUCK  (Emergency Priority)",
            bg="#ea580c",
            fg="#ffffff",
            activebackground="#c2410c",
            activeforeground="#ffffff",
            relief="flat",
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=lambda: self.dispatch_vehicle(VehicleType.FIRE_TRUCK),
        )
        self.btn_send_fire.pack(fill="x", pady=(0, 6))

        # Regular vehicle 2x2 grid
        grid = tk.Frame(card, bg=BG_CARD)
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        reg_specs = [
            (0, 0, "Send Car", VehicleType.CAR, "#2563eb"),
            (0, 1, "Send Scooter", VehicleType.SCOOTER, "#0d9488"),
            (1, 0, "Send Bike", VehicleType.BIKE, "#d97706"),
            (1, 1, "Send Heavy Vehicle", VehicleType.HEAVY, "#475569"),
        ]
        self.reg_dispatch_btns: Dict[VehicleType, tk.Button] = {}
        for r, col_i, label, vt, bg_hex in reg_specs:
            b = tk.Button(
                grid,
                text=label,
                bg=bg_hex,
                fg="#ffffff",
                activebackground="#334155",
                activeforeground="#ffffff",
                relief="flat",
                pady=5,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                command=lambda vtype=vt: self.dispatch_vehicle(vtype),
            )
            b.grid(row=r, column=col_i, sticky="ew", padx=2, pady=2)
            self.reg_dispatch_btns[vt] = b

        self.dispatch_toast = tk.Label(
            card,
            text="Ready to dispatch vehicles to any approach.",
            bg=BG_CARD,
            fg="#a7f3d0",
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.dispatch_toast.pack(fill="x", pady=(5, 0))

    def _select_dispatch_app(self, val: str) -> None:
        self.dispatch_app_var.set(val)
        self._refresh_dispatch_pills()

    def _select_burst(self, count: int) -> None:
        self.burst_var.set(count)
        self._refresh_dispatch_pills()

    def _refresh_dispatch_pills(self) -> None:
        cur_app = self.dispatch_app_var.get()
        for val, btn in self.app_buttons.items():
            active = val == cur_app
            btn.config(
                bg=ACCENT_BLUE if active else "#0f172a",
                fg="#091017" if active else FG_MUTED,
            )
        cur_burst = self.burst_var.get()
        for cnt, btn in self.burst_buttons.items():
            active = cnt == cur_burst
            btn.config(
                bg=ACCENT_GREEN if active else "#0f172a",
                fg="#052e16" if active else FG_MUTED,
            )

    def dispatch_vehicle(self, vtype: VehicleType) -> None:
        """Spawn one or burst vehicles from side-panel buttons."""
        target = self.dispatch_app_var.get()
        burst = 1 if VEHICLE_SPECS[vtype].is_emergency else max(1, self.burst_var.get())
        spawned_lanes: List[int] = []
        chosen_app = Approach.NORTH
        for i in range(burst):
            if target == "RANDOM":
                chosen_app = random.choice(CLOCKWISE_APPROACHES)
            else:
                chosen_app = Approach(target)
            veh = self.sim.spawn_vehicle(chosen_app, vtype, force=True)
            if veh is not None:
                spawned_lanes.append(veh.lane + 1)

        label = VEHICLE_SPECS[vtype].label
        if VEHICLE_SPECS[vtype].is_emergency:
            lane_txt = f"Lane {spawned_lanes[0]}" if spawned_lanes else ""
            prio_note = (
                "Priority Triggered"
                if self.sim.controller.policy == ControlPolicy.ADAPTIVE
                else "In Queue (Fixed Policy)"
            )
            self.dispatch_toast.config(
                text=f"Dispatched {label} -> {chosen_app.value} ({lane_txt}) — {prio_note}",
                fg="#fca5a5",
            )
        else:
            self.dispatch_toast.config(
                text=f"Dispatched {burst}x {label} -> {target if target == 'RANDOM' else chosen_app.value}",
                fg="#a7f3d0",
            )
        self.sim.last_approach_metrics = self.sim._compute_approach_metrics()
        self._update_telemetry()
        self.renderer.render(self.sim)

    def _build_policy_card(self) -> None:
        card = self._make_card("SIGNAL POLICY & SIMULATION")

        pol_row = tk.Frame(card, bg=BG_CARD)
        pol_row.pack(fill="x", pady=(0, 6))
        for text, val in [
            ("Adaptive Policy", ControlPolicy.ADAPTIVE.value),
            ("Fixed-Time Policy", ControlPolicy.FIXED.value),
        ]:
            rb = tk.Radiobutton(
                pol_row,
                text=text,
                variable=self.policy_var,
                value=val,
                bg=BG_CARD,
                fg=FG_TEXT,
                selectcolor=BG_INPUT,
                activebackground=BG_CARD,
                activeforeground=FG_TEXT,
                font=("Segoe UI", 9, "bold"),
                command=self._on_policy_change,
            )
            rb.pack(side="left", padx=(0, 12))

        play_row = tk.Frame(card, bg=BG_CARD)
        play_row.pack(fill="x", pady=(0, 6))
        self.pause_btn = tk.Button(
            play_row,
            text="Pause",
            bg="#334155",
            fg=FG_TEXT,
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self.toggle_pause,
        )
        self.pause_btn.pack(side="left", padx=(0, 4))

        tk.Button(
            play_row,
            text="Reset",
            bg="#334155",
            fg=FG_TEXT,
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self.reset_simulation,
        ).pack(side="left", padx=(0, 8))

        self.speed_buttons: Dict[float, tk.Button] = {}
        for spd in (0.5, 1.0, 2.0, 4.0):
            sb = tk.Button(
                play_row,
                text=f"{spd:g}x",
                relief="flat",
                padx=6,
                pady=3,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                command=lambda s=spd: self._set_speed(s),
            )
            sb.pack(side="left", padx=1)
            self.speed_buttons[spd] = sb
        self._refresh_speed_pills()

        tk.Checkbutton(
            card,
            text="Auto-Generate Background Traffic",
            variable=self.auto_spawn_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8),
            command=self._on_auto_spawn_toggle,
        ).pack(anchor="w", pady=(0, 6))

        # Bounded timing parameters
        bounds = tk.Frame(card, bg=BG_CARD)
        bounds.pack(fill="x")
        for col_i, (lbl, var, lo, hi) in enumerate(
            [
                ("Min G", self.g_min_var, 4, 25),
                ("Max G", self.g_max_var, 15, 65),
                ("Max Wait", self.w_max_var, 20, 90),
                ("Fixed G", self.t_fixed_var, 8, 45),
            ]
        ):
            tk.Label(bounds, text=lbl, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 7)).grid(
                row=0, column=col_i, sticky="w", padx=2
            )
            sp = tk.Spinbox(
                bounds,
                from_=lo,
                to=hi,
                increment=1.0,
                textvariable=var,
                width=6,
                bg=BG_INPUT,
                fg=FG_TEXT,
                buttonbackground="#334155",
                relief="flat",
                font=("Segoe UI", 8),
            )
            sp.grid(row=1, column=col_i, sticky="ew", padx=2)
            bounds.columnconfigure(col_i, weight=1)

        tk.Button(
            card,
            text="Update Timing Bounds",
            bg="#334155",
            fg=FG_TEXT,
            relief="flat",
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._apply_bounds,
        ).pack(fill="x", pady=(6, 0))

    def _build_counts_card(self) -> None:
        card = self._make_card("VEHICLE COUNTS & SYNTHETIC DATASET")

        scen_row = tk.Frame(card, bg=BG_CARD)
        scen_row.pack(fill="x", pady=(0, 6))
        self.scenario_combo = ttk.Combobox(
            scen_row,
            textvariable=self.scenario_var,
            values=[s.name for s in self.scenarios],
            state="readonly",
            font=("Segoe UI", 8),
        )
        self.scenario_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.scenario_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_scenario_selected())

        tk.Button(
            scen_row,
            text="Load CSV...",
            bg="#334155",
            fg=FG_TEXT,
            relief="flat",
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._load_csv_dialog,
        ).pack(side="right")

        cnt_row = tk.Frame(card, bg=BG_CARD)
        cnt_row.pack(fill="x", pady=(0, 6))
        for idx, app in enumerate(CLOCKWISE_APPROACHES):
            tk.Label(cnt_row, text=app.value.title(), bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).grid(
                row=0, column=idx, sticky="w", padx=2
            )
            sp = tk.Spinbox(
                cnt_row,
                from_=0,
                to=60,
                textvariable=self.count_vars[app],
                width=6,
                bg=BG_INPUT,
                fg=FG_TEXT,
                buttonbackground="#334155",
                relief="flat",
                font=("Segoe UI", 9, "bold"),
            )
            sp.grid(row=1, column=idx, sticky="ew", padx=2)
            cnt_row.columnconfigure(idx, weight=1)

        tk.Button(
            card,
            text="Apply Counts to Intersection",
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            pady=5,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self.apply_counts,
        ).pack(fill="x")

    def _build_telemetry_card(self) -> None:
        card = self._make_card("LIVE APPROACH TELEMETRY")

        self.approach_rows: Dict[Approach, Tuple[tk.Canvas, tk.Label, tk.Canvas, tk.Label]] = {}
        for app in CLOCKWISE_APPROACHES:
            row = tk.Frame(card, bg=BG_CARD)
            row.pack(fill="x", pady=2)

            dot = tk.Canvas(row, width=14, height=14, bg=BG_CARD, highlightthickness=0)
            dot.pack(side="left", padx=(0, 6))
            dot.create_oval(2, 2, 12, 12, fill=ACCENT_RED, outline="", tags="dot")

            lbl = tk.Label(
                row,
                text=f"{app.value:<5}  Q:0   PCU:0.0",
                bg=BG_CARD,
                fg=FG_TEXT,
                font=("Consolas", 8, "bold"),
                width=19,
                anchor="w",
            )
            lbl.pack(side="left")

            bar = tk.Canvas(row, width=110, height=12, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER_CARD)
            bar.pack(side="left", padx=(4, 6))

            w_lbl = tk.Label(
                row,
                text="0.0s",
                bg=BG_CARD,
                fg=FG_MUTED,
                font=("Consolas", 8),
                width=11,
                anchor="e",
            )
            w_lbl.pack(side="right")
            self.approach_rows[app] = (dot, lbl, bar, w_lbl)

        # Global KPI 2x2 readout
        kpi = tk.Frame(card, bg=BG_INPUT, padx=8, pady=6)
        kpi.pack(fill="x", pady=(6, 0))
        kpi.columnconfigure(0, weight=1)
        kpi.columnconfigure(1, weight=1)

        self.kpi_avg_wait = tk.Label(kpi, text="Avg Wait: 0.0s", bg=BG_INPUT, fg=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
        self.kpi_avg_wait.grid(row=0, column=0, sticky="w", pady=1)

        self.kpi_max_wait = tk.Label(kpi, text="Max Wait: 0.0s", bg=BG_INPUT, fg=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
        self.kpi_max_wait.grid(row=0, column=1, sticky="w", pady=1)

        self.kpi_cleared = tk.Label(kpi, text="Cleared: 0 veh", bg=BG_INPUT, fg=ACCENT_BLUE, font=("Segoe UI", 8, "bold"), anchor="w")
        self.kpi_cleared.grid(row=1, column=0, sticky="w", pady=1)

        self.kpi_emerg = tk.Label(kpi, text="Emerg Avg: 0.0s", bg=BG_INPUT, fg=ACCENT_GREEN, font=("Segoe UI", 8, "bold"), anchor="w")
        self.kpi_emerg.grid(row=1, column=1, sticky="w", pady=1)

    def _build_comparison_card(self) -> None:
        card = self._make_card("FIXED VS ADAPTIVE EVALUATION")
        self.compare_btn = tk.Button(
            card,
            text="Compare Fixed vs Adaptive Policies",
            bg=ACCENT_GREEN,
            fg="#052e16",
            activebackground="#059669",
            activeforeground="#ffffff",
            relief="flat",
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=self.open_comparison_dialog,
        )
        self.compare_btn.pack(fill="x")

    def _on_policy_change(self) -> None:
        pol = ControlPolicy(self.policy_var.get())
        self.sim.controller.set_policy(pol)
        self._update_telemetry()
        self.renderer.render(self.sim)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")

    def _set_speed(self, spd: float) -> None:
        self.speed_mult = spd
        self._refresh_speed_pills()

    def _refresh_speed_pills(self) -> None:
        for spd, btn in self.speed_buttons.items():
            active = abs(spd - self.speed_mult) < 1e-6
            btn.config(
                bg=ACCENT_BLUE if active else "#0f172a",
                fg="#091017" if active else FG_MUTED,
            )

    def _on_auto_spawn_toggle(self) -> None:
        self.sim.auto_spawn = bool(self.auto_spawn_var.get())

    def _apply_bounds(self) -> None:
        g_min = max(4.0, float(self.g_min_var.get()))
        g_max = max(g_min + 2.0, float(self.g_max_var.get()))
        w_max = max(g_min + 8.0, float(self.w_max_var.get()))
        t_fixed = max(5.0, float(self.t_fixed_var.get()))
        self.g_max_var.set(g_max)
        self.w_max_var.set(w_max)
        self.signal_config.g_min = g_min
        self.signal_config.g_max = g_max
        self.signal_config.w_max = w_max
        self.signal_config.t_fixed_green = t_fixed
        self.dispatch_toast.config(
            text=f"Updated bounds: Green=[{g_min:.0f}s,{g_max:.0f}s], W_max={w_max:.0f}s",
            fg=ACCENT_BLUE,
        )

    def _current_counts(self) -> Dict[Approach, int]:
        return {app: max(0, int(self.count_vars[app].get())) for app in CLOCKWISE_APPROACHES}

    def _current_modal_mix(self) -> Dict[VehicleType, float]:
        name = self.scenario_var.get()
        for sc in self.scenarios:
            if sc.name == name:
                return dict(sc.modal_mix)
        return dict(DEFAULT_MODAL_MIX)

    def _on_scenario_selected(self) -> None:
        name = self.scenario_var.get()
        for sc in self.scenarios:
            if sc.name == name:
                for app in CLOCKWISE_APPROACHES:
                    self.count_vars[app].set(sc.counts[app])
                self.apply_counts()
                self.dispatch_toast.config(text=f"Loaded scenario: {sc.name}", fg=ACCENT_BLUE)
                break

    def _load_csv_dialog(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Traffic Counts CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            loaded = load_custom_counts_csv(Path(path))
        except Exception as exc:
            messagebox.showerror("CSV Load Error", str(exc), parent=self)
            return
        self.scenarios = loaded
        self.scenario_combo.config(values=[s.name for s in self.scenarios])
        self.scenario_var.set(loaded[0].name)
        for app in CLOCKWISE_APPROACHES:
            self.count_vars[app].set(loaded[0].counts[app])
        self.apply_counts()
        self.dispatch_toast.config(text=f"Imported {len(loaded)} row(s) from CSV", fg=ACCENT_GREEN)

    def apply_counts(self) -> None:
        counts = self._current_counts()
        mix = self._current_modal_mix()
        self.sim.apply_vehicle_counts(counts, mix, seed_initial=True)
        self._update_telemetry()
        self.renderer.render(self.sim)

    def reset_simulation(self) -> None:
        self._apply_bounds()
        pol = ControlPolicy(self.policy_var.get())
        counts = self._current_counts()
        mix = self._current_modal_mix()
        self.sim = TrafficSimulation(
            signal_config=self.signal_config,
            policy=pol,
            seed=42,
            auto_spawn=bool(self.auto_spawn_var.get()),
            counts=counts,
            modal_mix=mix,
        )
        self.sim.apply_vehicle_counts(counts, mix, seed_initial=True)
        self._accum = 0.0
        self._update_telemetry()
        self.renderer.render(self.sim)

    def open_comparison_dialog(self) -> ComparisonDialog:
        self._apply_bounds()
        return ComparisonDialog(
            self,
            counts=self._current_counts(),
            modal_mix=self._current_modal_mix(),
            signal_config=self.signal_config,
            scenarios=self.scenarios,
        )

    def _update_telemetry(self) -> None:
        gm = self.sim.get_global_metrics()
        w_max = max(1.0, self.signal_config.w_max)
        for app in CLOCKWISE_APPROACHES:
            dot, lbl, bar, w_lbl = self.approach_rows[app]
            sig = self.sim.controller.get_signal_color(app)
            sig_hex = (
                ACCENT_GREEN
                if sig == SignalColor.GREEN
                else (ACCENT_AMBER if sig == SignalColor.YELLOW else ACCENT_RED)
            )
            dot.itemconfigure("dot", fill=sig_hex)

            m = gm.per_approach[app]
            em_tag = f" [{'AMB' if 'Ambulance' in m.emergency_type_label else 'FIRE'}]" if m.emergency_count > 0 else ""
            lbl.config(text=f"{app.value:<5} Q:{m.queued_count:<2} PCU:{m.pcu_demand:4.1f}{em_tag}")

            bar.delete("all")
            frac = min(1.0, m.max_wait / w_max)
            bar_col = ACCENT_GREEN if frac < 0.55 else (ACCENT_AMBER if frac < 0.85 else ACCENT_RED)
            if frac > 0.0:
                bar.create_rectangle(1, 1, 1 + int(108 * frac), 11, fill=bar_col, outline="")
            w_lbl.config(
                text=f"{m.max_wait:4.1f}/{w_max:.0f}s",
                fg=ACCENT_RED if m.emergency_count > 0 or frac >= 0.85 else FG_MUTED,
            )

        self.kpi_avg_wait.config(text=f"Avg Wait: {gm.avg_wait:.1f}s")
        self.kpi_max_wait.config(text=f"Max Wait: {gm.max_wait:.1f}s")
        self.kpi_cleared.config(text=f"Cleared: {gm.total_cleared} veh")
        self.kpi_emerg.config(
            text=f"Emerg Avg: {gm.emergency_avg_wait:.1f}s ({gm.emergency_cleared})"
        )

    def step_frame(self, real_dt: float = 0.02) -> None:
        """Advance physics accumulator and render one UI frame (useful for tests too)."""
        if not self.paused:
            self._accum += min(real_dt, 0.1) * self.speed_mult
            steps = 0
            while self._accum >= self.phys_dt and steps < 10:
                self.sim.step(self.phys_dt)
                self._accum -= self.phys_dt
                steps += 1
        self.renderer.render(self.sim)
        self._frame_count += 1
        if self._frame_count % 5 == 0:
            self._update_telemetry()

    def _tick(self) -> None:
        now = time.perf_counter()
        real_dt = now - self._last_wall
        self._last_wall = now
        self.step_frame(real_dt)
        self._after_id = self.after(20, self._tick)

    def destroy(self) -> None:
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        super().destroy()
