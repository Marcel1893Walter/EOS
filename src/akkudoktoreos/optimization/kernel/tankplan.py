"""Plan the on/off heater decision of a water tank for the lowest cost.

Greedy planner on top of ``simulate_tank``. It first makes sure the tank never falls below
its minimum temperature, then adds the cheapest remaining slots until the end temperature
reaches the target. Costs are per Wh of electricity. This is a heuristic, not an exact
optimum, and it ignores draw-off.
"""

import numpy as np

from akkudoktoreos.optimization.kernel.tank import TankResult, simulate_tank


class InfeasibleTankPlanError(ValueError):
    """Raised when no heater decision keeps the tank within its limits."""


def plan_tank_heater(
    start_c: float,
    volume_l: float,
    heater_power_w: float,
    efficiency: float,
    slot_hours: np.ndarray,
    cost_per_wh: np.ndarray,
    min_c: float,
    target_c: float,
    max_c: float,
    loss_w_per_k: float = 0.0,
    ambient_c: float = 20.0,
) -> tuple[np.ndarray, TankResult]:
    """Choose the heater on/off decision per slot for the lowest electricity cost.

    Args:
        start_c: Tank temperature at the start of the horizon [°C].
        volume_l: Water volume of the tank [l].
        heater_power_w: Electrical input power of the heater when on [W].
        efficiency: Share of the electrical input that becomes heat, in (0, 1].
        slot_hours: Length of each slot [h].
        cost_per_wh: Electricity cost per Wh in each slot [EUR/Wh].
        min_c: Lowest allowed tank temperature in any slot [°C].
        target_c: Tank temperature wanted at the end of the horizon [°C].
        max_c: Thermostat limit [°C].
        loss_w_per_k: Heat loss coefficient of the tank [W/K].
        ambient_c: Ambient temperature for the losses [°C].

    Returns:
        The decision per slot (0 or 1) and the simulated tank for that decision.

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
            start_c, volume_l, heater_power_w, efficiency, state, slot_hours, max_c,
            loss_w_per_k, ambient_c,
        )

    # Phase 1: keep the minimum. Heat the cheapest slot that is still ahead of the violation.
    for _ in range(n + 1):
        result = run()
        below = np.nonzero(result.temperature_c[1:] < min_c - 1e-9)[0]
        if below.size == 0:
            break
        k = int(below[0])
        candidates = [j for j in range(k + 1) if state[j] == 0]
        if not candidates:
            raise InfeasibleTankPlanError(f"Minimum {min_c} °C cannot be kept in slot {k}.")
        state[min(candidates, key=lambda j: cost[j])] = 1.0
    else:
        raise InfeasibleTankPlanError("Minimum could not be kept within the slot limit.")

    # Phase 2: reach the target at the end with the cheapest remaining slots.
    for _ in range(n + 1):
        result = run()
        if result.temperature_c[-1] >= target_c - 1e-9:
            return state.copy(), result
        candidates = [j for j in range(n) if state[j] == 0]
        if not candidates:
            raise InfeasibleTankPlanError(f"Target {target_c} °C cannot be reached.")
        state[min(candidates, key=lambda j: cost[j])] = 1.0
    raise InfeasibleTankPlanError("Target could not be reached within the slot limit.")
