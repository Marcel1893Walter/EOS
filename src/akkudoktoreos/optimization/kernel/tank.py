"""Single-node hot-water tank with an electric heater with three levels.

The tank has one temperature node. Each slot has a heater level: 0 = off, 1 = first power
level, 2 = second power level (for example two and three phases). A thermostat stops the
heater at the maximum temperature. Heat losses go to a constant ambient temperature.
Draw-off is not modelled. The functions here do not decide anything.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

WH_PER_K_PER_LITRE = 4.186 / 3.6  # water: 4186 J/(kg K) and 1 litre = 1 kg, in Wh/(K)
LEVELS = (0, 1, 2)


@dataclass(frozen=True)
class TankResult:
    """Temperatures and energies of one simulated tank.

    Attributes:
        temperature_c: Tank temperature at the start of each slot plus the end value, shape (n+1,).
        heat_wh: Heat delivered to the water per slot [Wh], shape (n,).
        electric_wh: Electrical energy drawn per slot [Wh], shape (n,).
    """

    temperature_c: np.ndarray
    heat_wh: np.ndarray
    electric_wh: np.ndarray


def simulate_tank(
    start_c: float,
    volume_l: float,
    level_power_w: Sequence[float],
    efficiency: float,
    state: np.ndarray,
    slot_hours: np.ndarray,
    max_c: float,
    loss_w_per_k: float = 0.0,
    ambient_c: float = 20.0,
) -> TankResult:
    """Simulate the tank temperature for a fixed heater level per slot.

    Args:
        start_c: Tank temperature at the start of the horizon [°C].
        volume_l: Water volume of the tank [l].
        level_power_w: Electrical power of the levels off, level 1 and level 2 [W].
        efficiency: Share of the electrical input that becomes heat, in (0, 1].
        state: Heater level per slot, 0, 1 or 2.
        slot_hours: Length of each slot [h].
        max_c: Thermostat limit; the heater adds no heat at or above it [°C].
        loss_w_per_k: Heat loss coefficient of the tank to the ambient [W/K].
        ambient_c: Ambient temperature for the losses [°C].

    Returns:
        The temperature trajectory and the per-slot heat and electric energy.

    Raises:
        ValueError: If the inputs have mismatching lengths or invalid values.
    """
    state = np.asarray(state, dtype=float)
    slot_hours = np.asarray(slot_hours, dtype=float)
    powers = np.asarray(level_power_w, dtype=float)
    if state.shape != slot_hours.shape:
        raise ValueError("state and slot_hours must have the same length.")
    if not np.all(np.isin(state, LEVELS)):
        raise ValueError("state values must be 0, 1 or 2.")
    if powers.shape != (3,) or np.any(powers < 0) or powers[0] != 0:
        raise ValueError("level_power_w must be three powers, the first (off) being zero.")
    if volume_l <= 0 or not 0 < efficiency <= 1:
        raise ValueError("volume_l must be positive and efficiency in (0, 1].")
    capacity = volume_l * WH_PER_K_PER_LITRE
    n = len(state)
    temps = np.empty(n + 1)
    temps[0] = start_c
    heat = np.zeros(n)
    electric = np.zeros(n)
    for k in range(n):
        t = temps[k]
        level = int(state[k])
        on = level > 0 and t < max_c
        electric[k] = powers[level] * slot_hours[k] if on else 0.0
        heat[k] = electric[k] * efficiency
        loss_wh = loss_w_per_k * (t - ambient_c) * slot_hours[k]
        temps[k + 1] = t + (heat[k] - loss_wh) / capacity
    return TankResult(temperature_c=temps, heat_wh=heat, electric_wh=electric)


@dataclass(frozen=True)
class TankParams:
    """Parameters of one hot-water tank with an electric heater with two power levels.

    Attributes:
        start_c: Tank temperature at the start of the horizon [°C].
        volume_l: Water volume [l].
        level_power_w: Electrical power of the levels off, level 1 and level 2 [W].
        efficiency: Share of the electrical input that becomes heat, in (0, 1].
        min_c: Lowest allowed temperature in any slot [°C].
        target_c: Temperature wanted at the end of the horizon [°C].
        max_c: Thermostat limit [°C].
        loss_w_per_k: Heat loss coefficient [W/K].
        ambient_c: Ambient temperature for the losses [°C].
        gas_cost_per_wh: Cost of 1 Wh of heat from gas [EUR/Wh]. Grid power is used only
            when it is cheaper; None disables this rule.
    """

    start_c: float
    volume_l: float
    level_power_w: tuple[float, float, float]
    efficiency: float
    min_c: float
    target_c: float
    max_c: float
    loss_w_per_k: float = 0.0
    ambient_c: float = 20.0
    gas_cost_per_wh: Optional[float] = None
