"""The hot-water tank as a thermal device of the planning problem.

The tank has one temperature state (the water temperature). Its heater is a heat source with
two power levels, so its operating table has two points: the heat of each level, which is the
electric power times the heater efficiency. The room-model comfort band is reused for the tank:
the band is the allowed temperature range, and the target is the temperature wanted at the end
of the horizon (the end value of the stored heat holds it, the same way as for a room).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from akkudoktoreos.devices.models.thermal import ThermalParams
from akkudoktoreos.optimization.request.thermal import ThermalDeviceInfo
from akkudoktoreos.devices.settings.waterheatersettings import WaterHeaterSettings
from akkudoktoreos.optimization.kernel.tank import WH_PER_K_PER_LITRE
from akkudoktoreos.thermal.thermalmodels import ThermalComfortBand

# Name of the tank in the planning problem; the solution finds its heater levels by it.
WATER_TANK_NAME = "water_tank"

# Price of a Kelvin hour outside the allowed range and below the protection minimum [EUR/Kh].
# Placeholders until the user sets them; they keep the tank inside its limits.
TANK_OUT_OF_RANGE_EUR_PER_KH = 10
TANK_PROTECTION_EUR_PER_KH = 10


@dataclass(frozen=True)
class WaterTankDevice:
    """The tank of the planning problem with the prices of its band."""

    params: ThermalParams
    bands: tuple[ThermalComfortBand, ...]
    out_of_range_eur_per_kh: float
    protection_eur_per_kh: float


def water_tank_device(
    settings: WaterHeaterSettings,
    start_c: float,
    slot_hours: np.ndarray,
    blocked: Optional[np.ndarray] = None,
    hours_of_day: Optional[np.ndarray] = None,
) -> WaterTankDevice:
    """Build the one-state thermal device of the tank.

    Args:
        settings: The water heater configuration.
        start_c: Water temperature at the start of the horizon [°C].
        slot_hours: Hours covered by each slot [h].
        blocked: True where the heater must not run, per slot; None = may run.
        hours_of_day: Local hour (0-23) at the start of each slot. Needed for the hot water draw
            and the day reserve; None = no draw and the hard minimum in every slot.

    Returns:
        The tank device of the planning problem.
    """
    hours = np.asarray(slot_hours, dtype=float)
    slots = len(hours)
    capacity = settings.tank_volume_l * WH_PER_K_PER_LITRE  # [Wh/K]
    loss = settings.loss_w_per_k  # [W/K]
    ambient = settings.ambient_c

    # Hot water drawn in each slot [W, average over the slot]. A draw of P watts cools the tank
    # like an outdoor temperature lower by P / loss, so it enters through the outdoor term.
    draw_w = np.zeros(slots)
    in_window = np.zeros(slots, dtype=bool)
    if hours_of_day is not None:
        clock_h = np.asarray(hours_of_day, dtype=int) % 24  # local hour per slot, not slot length
        profile = np.asarray(settings.draw_profile_kwh_h, dtype=float)
        draw_w = profile[clock_h] * 1000.0
        in_window = (clock_h >= settings.day_reserve_start_h) & (clock_h < settings.day_reserve_end_h)
    if np.any(draw_w > 0.0) and loss <= 0:
        raise ValueError("A hot water draw needs a heat loss greater than zero to be planned.")
    outdoor = ambient - draw_w / loss if loss > 0 else np.full(slots, ambient)

    # Exact step of T' = (Q - loss (T - ambient)) / capacity over one slot.
    if loss > 0:
        decay = np.exp(-loss * hours / capacity)
        heat_gain = (1.0 - decay) / loss  # [K/W] per slot
    else:
        decay = np.ones(slots)
        heat_gain = hours / capacity
    a = decay.reshape(slots, 1, 1)
    b = heat_gain.reshape(slots, 1)
    e = (1.0 - decay).reshape(slots, 1)  # the ambient term, with the outdoor term below

    level1_heat = settings.power_w_two_phase * settings.efficiency
    level2_heat = settings.power_w_three_phase * settings.efficiency
    points = np.array([[level1_heat, level2_heat]] * slots)
    electric = np.array([[settings.power_w_two_phase, settings.power_w_three_phase]] * slots)

    # The hard minimum holds in every slot; the day reserve raises it inside the day window.
    comfort_min = np.where(in_window, max(settings.temperature_min_c, settings.day_reserve_c),
                           settings.temperature_min_c)
    end_heat = loss * (settings.target_temperature_c - ambient)
    params = ThermalParams(
        initial_temperature_c=np.array([start_c]),
        dynamics_a=a,
        dynamics_b=b,
        dynamics_e=e,
        outdoor_c=outdoor,
        slot_hours=hours,
        comfort_min_c=comfort_min,
        comfort_max_c=np.full(slots, settings.temperature_max_c),
        operating_heat_w=points,
        operating_electric_w=electric,
        operating_count=np.full(slots, 2),
        capacity_wh_per_k=np.array([capacity]),
        reference_temperature_c=np.array([settings.target_temperature_c]),
        reference_heat_w=max(end_heat, 0.0),
        terminal_alt_heat_cost_per_wh=settings.gas_cost_per_kwh_heat / 1000.0,
        blocked=blocked,
        name=WATER_TANK_NAME,
    )
    bands = tuple(
        ThermalComfortBand(
            min_temperature_c=float(comfort_min[slot]),
            target_temperature_c=settings.target_temperature_c,
            max_temperature_c=settings.temperature_max_c,
        )
        for slot in range(slots)
    )
    return WaterTankDevice(
        params=params,
        bands=bands,
        out_of_range_eur_per_kh=TANK_OUT_OF_RANGE_EUR_PER_KH,
        protection_eur_per_kh=TANK_PROTECTION_EUR_PER_KH,
    )


def water_tank_info(
    settings: Optional[WaterHeaterSettings],
    start_c: Optional[float],
    slot_duration_h: float,
    first_slot_fraction: float,
    slots: int,
    pv_wh: np.ndarray,
    load_wh: np.ndarray,
    import_price_per_wh: np.ndarray,
    hours_of_day: Optional[np.ndarray] = None,
) -> Optional[ThermalDeviceInfo]:
    """Return the tank as a thermal device of the request, or None if it is not planned.

    The heater is not restricted to PV surplus: every slot may run, and the optimizer chooses
    per slot by cost (PV, battery or grid electricity against the gas boiler's heat).
    """
    if settings is None or not settings.enabled or start_c is None:
        return None
    hours = np.full(slots, slot_duration_h, dtype=float)
    hours[0] *= first_slot_fraction
    device = water_tank_device(settings, start_c, hours, blocked=None, hours_of_day=hours_of_day)
    return ThermalDeviceInfo(
        source_id=settings.device_id,
        zone_id="water_tank",
        params=device.params,
        bands=device.bands,
        comfort_eur_per_kh=device.out_of_range_eur_per_kh,
        protection_eur_per_kh=device.protection_eur_per_kh,
    )
