"""Single-node hot-water tank with an electric heater and a fixed on/off decision.

Step toward a tank device in the planning kernel. The tank has one temperature node.
The heater is either fully on or off in each slot. A thermostat stops the heater at the
maximum temperature. Heat losses go to a constant ambient temperature. Draw-off is not
modelled. All functions here are pure numpy and do not decide anything.
"""

from dataclasses import dataclass

import numpy as np

WH_PER_K_PER_LITRE = 4.186 / 3.6  # water: 4186 J/(kg K) and 1 litre = 1 kg, in Wh/(K)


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
    heater_power_w: float,
    efficiency: float,
    state: np.ndarray,
    slot_hours: np.ndarray,
    max_c: float,
    loss_w_per_k: float = 0.0,
    ambient_c: float = 20.0,
) -> TankResult:
    """Simulate the tank temperature for a fixed on/off heater decision.

    Args:
        start_c: Tank temperature at the start of the horizon [°C].
        volume_l: Water volume of the tank [l].
        heater_power_w: Electrical input power of the heater when on [W].
        efficiency: Share of the electrical input that becomes heat in the water, in (0, 1].
        state: Heater decision per slot, 0 = off, 1 = on.
        slot_hours: Length of each slot [h].
        max_c: Thermostat limit; the heater does not add heat at or above it [°C].
        loss_w_per_k: Heat loss coefficient of the tank to the ambient [W/K].
        ambient_c: Ambient temperature for the losses [°C].

    Returns:
        The temperature trajectory and the per-slot heat and electric energy.

    Raises:
        ValueError: If the inputs have mismatching lengths or invalid values.
    """
    state = np.asarray(state, dtype=float)
    slot_hours = np.asarray(slot_hours, dtype=float)
    if state.shape != slot_hours.shape:
        raise ValueError("state and slot_hours must have the same length.")
    if not np.all(np.isin(state, (0.0, 1.0))):
        raise ValueError("state values must be 0 or 1.")
    if volume_l <= 0 or heater_power_w < 0 or not 0 < efficiency <= 1:
        raise ValueError("volume_l must be positive, heater_power_w not negative, efficiency in (0, 1].")
    capacity = volume_l * WH_PER_K_PER_LITRE
    n = len(state)
    temps = np.empty(n + 1)
    temps[0] = start_c
    heat = np.zeros(n)
    electric = np.zeros(n)
    for k in range(n):
        t = temps[k]
        on = state[k] > 0 and t < max_c
        electric[k] = heater_power_w * slot_hours[k] if on else 0.0
        heat[k] = electric[k] * efficiency
        loss_wh = loss_w_per_k * (t - ambient_c) * slot_hours[k]
        temps[k + 1] = t + (heat[k] - loss_wh) / capacity
    return TankResult(temperature_c=temps, heat_wh=heat, electric_wh=electric)


@dataclass(frozen=True)
class TankParams:
    """Parameters of one hot-water tank with an electric heater.

    Attributes:
        start_c: Tank temperature at the start of the horizon [°C].
        volume_l: Water volume [l].
        heater_power_w: Electrical input power when on [W].
        efficiency: Share of the electrical input that becomes heat, in (0, 1].
        min_c: Lowest allowed temperature in any slot [°C].
        target_c: Temperature wanted at the end of the horizon [°C].
        max_c: Thermostat limit [°C].
        loss_w_per_k: Heat loss coefficient [W/K].
        ambient_c: Ambient temperature for the losses [°C].
    """

    start_c: float
    volume_l: float
    heater_power_w: float
    efficiency: float
    min_c: float
    target_c: float
    max_c: float
    loss_w_per_k: float = 0.0
    ambient_c: float = 20.0
