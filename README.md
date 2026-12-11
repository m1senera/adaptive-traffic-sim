# PS03 — Adaptive Traffic Signal Management

An interactive Python 3.14 (`tkinter`) prototype for **PS03 – Adaptive Traffic Signal Management**. It simulates a 4-approach signalized intersection with heterogeneous urban traffic, cascading start-up reaction waves, bounded adaptive green timing, predefined emergency preemption, maximum waiting-interval enforcement, side-panel live vehicle dispatching, and a Fixed vs Adaptive policy benchmark dashboard.

## Features

- **Four-Approach Intersection Simulation (`NORTH`, `EAST`, `SOUTH`, `WEST`)**:
  - 2 incoming + 2 outgoing lanes per approach with double yellow medians, crosswalks, stop bars, inductive detector loop overlays, and smooth straight / left / right turn trajectories.
- **Six Realistic Vehicle Classes**:
  - `Car`, `Scooter`, `Bike`, `Heavy Vehicle` (Truck/Bus), `Ambulance` (Priority Rank 2), and `Fire Truck` (Priority Rank 1).
  - Distinct top-down vector silhouettes, brake lights, turn indicators, and 6 Hz flashing emergency lightbars + expanding siren ripples.
- **Realistic Acceleration & Cascading Start-Up Wave**:
  - Intelligent Driver Model (IDM) longitudinal kinematics with per-class acceleration, desired speed, headway, and minimum gap.
  - Explicit queued start-up reaction delay: the front vehicle moves first (`lead_reaction`), and each following vehicle starts only after its leader moves plus its own reaction time (`follow_reaction + jitter`), creating a visible cascading start-up wave.
- **Adaptive Signal Controller**:
  - **Bounded Green Durations**: Strictly enforces `g_min <= green <= g_max` (default `8s` to `35s`) scaled by Passenger Car Unit (PCU) demand and gap-out detection.
  - **Predefined Emergency Priority**: Detects Ambulance / Fire Truck approaches, immediately preempts conflicting greens (after minimum safety green), holds green until emergency clearance, and tie-breaks by wait time, priority rank (`Ambulance > Fire Truck`), and proximity.
  - **Maximum Waiting Interval (`W_max`)**: Prevents starvation on low-volume side streets by capping green durations and forcing phase switches before waiting vehicles exceed `W_max`.
- **Interactive Side Panel**:
  - **Dispatch Vehicles**: Choose `North / East / South / West / Random`, burst size (`x1 / x3 / x5`), and click **Send Ambulance**, **Send Fire Truck**, **Send Car**, **Send Scooter**, **Send Bike**, or **Send Heavy Vehicle** at any time.
  - **Synthetic Dataset & Counts**: Load scenarios from `data/synthetic_traffic_dataset.csv` or import any custom CSV, adjust 4-approach counts, and switch live between **Adaptive** and **Fixed-Time** policies.
  - **Policy Comparison Dashboard**: Compare Fixed vs Adaptive on identical deterministic traffic streams with grouped approach bar charts, waiting-time trajectory plots, multi-scenario benchmarks, and CSV report export.

## Project Structure

- `models.py` — Enums, vehicle physical specs (`VEHICLE_SPECS`), signal config, and telemetry dataclasses.
- `geometry.py` — Metric 4-way intersection coordinates and smooth turning arc evaluation.
- `datasets.py` — Default synthetic 4-approach dataset generator and CSV loaders.
- `controller.py` — Fixed-time and Adaptive signal controller (bounded greens, emergency priority, `W_max`).
- `simulation.py` — Microscopic IDM + cascading start-up wave traffic engine.
- `comparison.py` — Deterministic headless Fixed vs Adaptive policy benchmark & CSV/JSON export.
- `renderer.py` — 1:1 aspect-ratio 2D vector `tkinter.Canvas` renderer.
- `ui.py` — Dark-theme Tkinter GUI, dispatch side panel, telemetry, and comparison chart dialog.
- `algorithm_1_best.py` — **Algorithm 1** time-of-day adaptive algorithm (`MORNING_PEAK`, `MIDDAY`, `EVENING_PEAK`, `NIGHT`) with emergency preemption, `W_max` anti-starvation, and Corporate Office tidal priority.
- `algorithm_2_custom.py` — **Algorithm 2 (Adaptive Green Wave)**: Synchronized arterial progression across `J1–J5` (`8.8s` offsets at `12.5 m/s`) and `J3–J6` Tech Park Blvd (`16.8s`), reversing direction between Morning Inward and Evening Outward peaks while preserving `W_max` and emergency preemption.
- `algorithm_3_custom.py` — **Algorithm 3 (Blank Starter)** ready for you to write and compare a third custom Python algorithm live.
- `corridor_sim.py` — Expanded **6-junction arterial city map** (`J1–J6`) with 24 branching tree roads, **Corporate Office Tech Park** (Morning Inward & Evening Outward peaks), 2 Hospitals, 1 Fire Station, 6 Houses (round-trip missions), and Zebra Crossing pedestrian simulation.
- `run.py` & `click_me_to_run.bat` — One-command launcher (`python run.py` or double-click `click_me_to_run.bat`) that starts the simulator and opens the browser.
- `web_server.py` & `web/index.html` — Zero-dependency HTTP server and zoomable 60 FPS HTML5 Canvas web simulator (6-Junction Corridor Map + Single Junction modes, `Fixed` + `Algo 1 / 2 / 3` switcher, hot `Reload .py`, and Multi-Algorithm comparison charts).
- `main.py` — CLI and desktop GUI entry point.
- `tests/` — Unit, corridor, multi-algorithm, launcher, web service, and UI smoke test suites.

## Running

Zero external dependencies beyond Python 3 standard library (`tkinter` + `http.server`).

```powershell
# Quick Launch (starts http://127.0.0.1:8765 and opens your browser automatically)
python run.py
# Or double-click click_me_to_run.bat on Windows

# Code your own algorithms in:
#   algorithm_2_custom.py
#   algorithm_3_custom.py
# Then click "Reload .py" in the browser side panel to test and compare them against Fixed & Algo 1!

# Launch the desktop Tkinter visual simulator
python main.py

# Run headless Fixed vs Adaptive benchmark across all 5 synthetic scenarios
python main.py --compare

# Run all unit & UI smoke tests
python -m unittest discover -s tests -v
```
