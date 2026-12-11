"""Synthetic four-approach traffic dataset generator and CSV loader."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

from models import Approach, ScenarioPreset, VehicleType

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "synthetic_traffic_dataset.csv"

DEFAULT_SCENARIO_ROWS: List[Dict[str, str]] = [
    {
        "scenario": "Morning Rush (N/E Inbound Peak)",
        "time_of_day": "08:30",
        "description": "Heavy inbound North & East flows vs light opposing corridors",
        "north": "26",
        "east": "22",
        "south": "7",
        "west": "6",
        "car_share": "0.38",
        "scooter_share": "0.28",
        "bike_share": "0.24",
        "heavy_share": "0.10",
    },
    {
        "scenario": "Evening Peak (S/W Outbound Peak)",
        "time_of_day": "17:45",
        "description": "Heavy South & West commuter return surge",
        "north": "8",
        "east": "7",
        "south": "25",
        "west": "23",
        "car_share": "0.40",
        "scooter_share": "0.27",
        "bike_share": "0.23",
        "heavy_share": "0.10",
    },
    {
        "scenario": "Midday Balanced Urban",
        "time_of_day": "13:00",
        "description": "Moderate balanced urban mixed-traffic demand",
        "north": "13",
        "east": "12",
        "south": "14",
        "west": "11",
        "car_share": "0.42",
        "scooter_share": "0.22",
        "bike_share": "0.18",
        "heavy_share": "0.18",
    },
    {
        "scenario": "Night Off-Peak Sparse",
        "time_of_day": "22:30",
        "description": "Light late-evening arrivals across all four approaches",
        "north": "4",
        "east": "3",
        "south": "5",
        "west": "2",
        "car_share": "0.55",
        "scooter_share": "0.15",
        "bike_share": "0.15",
        "heavy_share": "0.15",
    },
    {
        "scenario": "Heavy Arterial vs Side Street",
        "time_of_day": "10:15",
        "description": "Busy East-West freight arterial intersecting quiet North-South side street",
        "north": "4",
        "east": "24",
        "south": "5",
        "west": "22",
        "car_share": "0.36",
        "scooter_share": "0.20",
        "bike_share": "0.18",
        "heavy_share": "0.26",
    },
]

DEFAULT_MODAL_MIX: Dict[VehicleType, float] = {
    VehicleType.CAR: 0.42,
    VehicleType.SCOOTER: 0.24,
    VehicleType.BIKE: 0.20,
    VehicleType.HEAVY: 0.14,
}


def normalize_modal_mix(raw_mix: Dict[VehicleType, float]) -> Dict[VehicleType, float]:
    """Normalize regular vehicle share weights so they sum to 1.0."""
    cleaned = {
        vt: max(0.0, float(raw_mix.get(vt, 0.0)))
        for vt in (VehicleType.CAR, VehicleType.SCOOTER, VehicleType.BIKE, VehicleType.HEAVY)
    }
    total = sum(cleaned.values())
    if total <= 0.0:
        return dict(DEFAULT_MODAL_MIX)
    return {vt: val / total for vt, val in cleaned.items()}


def ensure_default_dataset(path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Create the default synthetic 4-approach CSV dataset if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fieldnames = list(DEFAULT_SCENARIO_ROWS[0].keys())
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(DEFAULT_SCENARIO_ROWS)
    return path


def _parse_int(row: Dict[str, str], keys: Tuple[str, ...], default: int = 0) -> int:
    for key in keys:
        if key in row and str(row[key]).strip() != "":
            return max(0, int(float(row[key])))
    return default


def _parse_float(row: Dict[str, str], keys: Tuple[str, ...], default: float) -> float:
    for key in keys:
        if key in row and str(row[key]).strip() != "":
            return max(0.0, float(row[key]))
    return default


def load_scenarios_from_csv(path: Path | str = DEFAULT_DATASET_PATH) -> List[ScenarioPreset]:
    """Load named 4-approach traffic scenarios from a CSV file."""
    csv_path = Path(path)
    if csv_path == DEFAULT_DATASET_PATH:
        ensure_default_dataset(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    scenarios: List[ScenarioPreset] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Dataset CSV has no header row: {csv_path}")
        lowered_fields = {f.strip().lower(): f for f in reader.fieldnames}
        for idx, raw_row in enumerate(reader, start=1):
            row = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k}
            if not any(row.values()):
                continue

            counts = {
                Approach.NORTH: _parse_int(row, ("north", "north_count", "n"), -1),
                Approach.EAST: _parse_int(row, ("east", "east_count", "e"), -1),
                Approach.SOUTH: _parse_int(row, ("south", "south_count", "s"), -1),
                Approach.WEST: _parse_int(row, ("west", "west_count", "w"), -1),
            }
            if any(c < 0 for c in counts.values()):
                missing = [a.name.lower() for a, c in counts.items() if c < 0]
                raise ValueError(
                    f"Row {idx} in {csv_path.name} is missing required approach counts: {', '.join(missing)} "
                    f"(found columns: {', '.join(lowered_fields.keys())})"
                )

            name = row.get("scenario") or row.get("name") or f"CSV Row {idx}"
            time_of_day = row.get("time_of_day") or row.get("time") or "08:00"
            description = row.get("description") or f"Imported counts (N={counts[Approach.NORTH]}, E={counts[Approach.EAST]}, S={counts[Approach.SOUTH]}, W={counts[Approach.WEST]})"
            mix = normalize_modal_mix(
                {
                    VehicleType.CAR: _parse_float(row, ("car_share", "car"), DEFAULT_MODAL_MIX[VehicleType.CAR]),
                    VehicleType.SCOOTER: _parse_float(row, ("scooter_share", "scooter"), DEFAULT_MODAL_MIX[VehicleType.SCOOTER]),
                    VehicleType.BIKE: _parse_float(row, ("bike_share", "bike"), DEFAULT_MODAL_MIX[VehicleType.BIKE]),
                    VehicleType.HEAVY: _parse_float(row, ("heavy_share", "heavy"), DEFAULT_MODAL_MIX[VehicleType.HEAVY]),
                }
            )
            scenarios.append(
                ScenarioPreset(
                    name=name,
                    description=description,
                    counts=counts,
                    modal_mix=mix,
                    time_of_day=time_of_day,
                )
            )

    if not scenarios:
        raise ValueError(f"Dataset CSV contains no valid rows: {csv_path}")
    return scenarios


def load_custom_counts_csv(path: Path | str) -> List[ScenarioPreset]:
    """Load arbitrary user CSV with north/east/south/west counts."""
    return load_scenarios_from_csv(path)
