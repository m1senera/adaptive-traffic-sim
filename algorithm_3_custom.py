"""Algorithm 3 - Custom Signal Control Algorithm (Blank Starter File).

Write your own adaptive traffic signal logic below, save the file, and click
"Reload .py" in the simulator (or restart with run.bat / run.py) to test it live.

See `algorithm_1_best.py` for a full reference implementation and all fields
available on `ctx` (AlgorithmContext) and `AlgorithmDecision`.
"""

from __future__ import annotations

from typing import Optional

from models import (
    AlgorithmContext,
    AlgorithmDecision,
    Approach,
    SignalConfig,
)

ALGORITHM_NAME = "Custom Algorithm 3"


def compute_bounded_green_by_time_of_day(
    pcu_demand: float,
    max_other_wait: float,
    approach: Approach,
    time_period: str,
    config: SignalConfig,
    is_office_corridor: bool = False,
) -> Optional[float]:
    """Optional: Return a bounded green duration in [config.g_min, config.g_max]."""
    # TODO: Write your green-duration logic here
    return None


def decide_signal_phase(ctx: AlgorithmContext) -> Optional[AlgorithmDecision]:
    """Main signal decision function called every simulation step.

    Return an `AlgorithmDecision(action=...)` to control the signal, or `None`
    while blank (the simulator will safely fall back to a fixed cycle).
    """
    # TODO: Write your Algorithm 3 logic here
    return None
