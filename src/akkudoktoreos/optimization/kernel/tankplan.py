"""Plan the heater level per slot of a water tank for the lowest cost.

Greedy planner on top of ``simulate_tank``. Levels are 0 (off), 1 and 2. It first makes sure
the tank never falls below its minimum temperature, then raises the cheapest remaining slots
until the end temperature reaches the target. A level with zero power is skipped. Costs are
per Wh of electricity. This is a heuristic, not an exact optimum, and it ignores draw-off.
"""

from typing import Optional

import numpy as np

from akkudoktoreos.optimization.kernel.tank import TankResult, simulate_tank


class InfeasibleTankPlanError(ValueError):
    """Raised when no heater decision keeps the tank within its limits."""


def _raised(level: int, powers: tuple[float, float, float]) -> Optional[int]:
    """Return the next available level above ``level``, or None if there is none."""
    for candidate in range(level + 1, len(powers)):
        if powers[candidate] > 0:
            return candidate
    return None


def plan_tank_heater(
    start_c: float,
    volume_l: float,
    level_power_w: tuple[float, float, float],
    efficiency: float,
    slot_hours: np.ndarray,
    cost_per_wh: np.ndarray,
    min_c: float,
    target_c: float,
    max_c: float,
    loss_w_per_k: float = 0.0,
    ambient_c: float = 20.0,
    allowed: Optional[np.ndarray] = None,
    strict_target: bool = True,
) -> tuple[np.ndarray, TankResult]:
    """Choose the heater level per slot for the lowest electricity cost.

    Args:
        start_c: Tank temperature at the start of the horizon [°C].
        volume_l: Water volume of the tank [l].
        level_power_w: Electrical power of the levels off, level 1 and level 2 [W].
        efficiency: Share of the electrical input that becomes heat, in (0, 1].
        slot_hours: Length of each slot [h].
        cost_per_wh: Electricity cost per Wh in each slot [EUR/Wh].
        min_c: Lowest allowed tank temperature in any slot [°C].
        target_c: Tank temperature wanted at the end of the horizon [°C].
        max_c: Thermostat limit [°C].
        loss_w_per_k: Heat loss coefficient of the tank [W/K].
        ambient_c: Ambient temperature for the losses [°C].
        allowed: Slots where the heater may be raised to reach the target. None allows all.
        strict_target: If False, an unreachable target keeps the state of the minimum phase.

    Returns:
        The level per slot (0, 1 or 2) and the simulated tank for that decision.

    Raises:
        InfeasibleTankPlanError: If the minimum cannot be kept or the target cannot be reached.
    """
    slot_hours = np.asarray(slot_hours, dtype=float)
    cost = np.asarray(cost_per_wh, dtype=float)
    n = len(slot_hours)
    if cost.shape != (n,):
        raise ValueError("cost_per_wh must have one value per slot.")
    state = np.zeros(n)

    def run() -> TankResult:
        return simulate_tank(
            start_c, volume_l, level_power_w, efficiency, state, slot_hours, max_c,
            loss_w_per_k, ambient_c,
        )

    def cheapest_raisable(slots: list[int]) -> Optional[int]:
        options = [j for j in slots if _raised(int(state[j]), level_power_w) is not None]
        return min(options, key=lambda j: cost[j]) if options else None

    # Phase 1: keep the minimum. Raise the cheapest slot that is still ahead of the violation.
    for _ in range(3 * n + 1):
        result = run()
        below = np.nonzero(result.temperature_c[1:] < min_c - 1e-9)[0]
        if below.size == 0:
            break
        k = int(below[0])
        j = cheapest_raisable(list(range(k + 1)))
        if j is None:
            raise InfeasibleTankPlanError(f"Minimum {min_c} °C cannot be kept in slot {k}.")
        state[j] = _raised(int(state[j]), level_power_w)  # type: ignore[assignment]
    else:
        raise InfeasibleTankPlanError("Minimum could not be kept within the slot limit.")

    # Phase 2: reach the target at the end with the cheapest remaining raise.
    for _ in range(3 * n + 1):
        result = run()
        if result.temperature_c[-1] >= target_c - 1e-9:
            return state.copy(), result
        candidates = list(range(n)) if allowed is None else [i for i in range(n) if allowed[i]]
        j = cheapest_raisable(candidates)
        if j is None:
            if not strict_target:
                return state.copy(), result
            raise InfeasibleTankPlanError(f"Target {target_c} °C cannot be reached.")
        state[j] = _raised(int(state[j]), level_power_w)  # type: ignore[assignment]
    raise InfeasibleTankPlanError("Target could not be reached within the slot limit.")
