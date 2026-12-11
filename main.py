"""Entry point for PS03 Adaptive Traffic Signal Management prototype."""

from __future__ import annotations

import argparse
from typing import Optional

from comparison import run_all_scenarios_benchmark
from datasets import DEFAULT_DATASET_PATH, load_scenarios_from_csv
from models import SignalConfig


def print_comparison_table(duration: float = 240.0) -> None:
    """Run headless Fixed vs Adaptive comparison across all synthetic scenarios."""
    scenarios = load_scenarios_from_csv(DEFAULT_DATASET_PATH)
    cfg = SignalConfig()
    results = run_all_scenarios_benchmark(scenarios, signal_config=cfg, duration=duration)

    print("\nPS03 - Fixed vs Adaptive Traffic Signal Policy Comparison")
    print(f"Dataset: {DEFAULT_DATASET_PATH}")
    print(f"Bounds : Green=[{cfg.g_min:.0f}s, {cfg.g_max:.0f}s], W_max={cfg.w_max:.0f}s, Fixed={cfg.t_fixed_green:.0f}s, Duration={duration:.0f}s")
    print("=" * 114)
    print(
        f"{'Scenario':<34} | {'Fixed Avg':>9} | {'Adap Avg':>9} | {'Wait Diff':>9} | "
        f"{'Fixed Max':>9} | {'Adap Max':>9} | {'Emerg (F/A)':>13} | {'Viol(F/A)':>9}"
    )
    print("-" * 114)
    for name, res in results:
        print(
            f"{name[:34]:<34} | {res.fixed.avg_wait:>8.2f}s | {res.adaptive.avg_wait:>8.2f}s | "
            f"{res.avg_wait_reduction_pct:>+8.1f}% | {res.fixed.max_wait:>8.2f}s | {res.adaptive.max_wait:>8.2f}s | "
            f"{res.fixed.emergency_avg_wait:>5.1f}s/{res.adaptive.emergency_avg_wait:>5.1f}s | "
            f"{res.fixed.w_max_violations:>3}/{res.adaptive.w_max_violations:<5}"
        )
    print("=" * 114)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="PS03 - Adaptive Traffic Signal Management Simulator"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run headless Fixed vs Adaptive comparison across all synthetic scenarios",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=240.0,
        help="Simulation duration in seconds for --compare mode (default: 240)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Initial scenario name substring to load in the GUI or web simulator",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Run the local web browser simulator server instead of the desktop Tkinter window",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for --web server (default: 8765)",
    )
    args = parser.parse_args(argv)

    if args.compare:
        print_comparison_table(duration=args.duration)
        return

    if args.web:
        from web_server import run_server

        run_server(port=args.port, initial_scenario=args.scenario)
        return

    from ui import TrafficSimApp

    app = TrafficSimApp(initial_scenario=args.scenario)
    app.mainloop()


if __name__ == "__main__":
    main()
