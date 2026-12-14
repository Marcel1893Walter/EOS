"""Water heater inputs of the planning request: tank temperature and problem fields.

The tank temperature is read from its measurement key like a battery SoC. Without a fresh
value the heater is not planned for this run, and a warning says why.
"""

import math
from typing import Any, Optional

import numpy as np

from akkudoktoreos.devices.settings.waterheatersettings import WaterHeaterSettings
from akkudoktoreos.optimization.kernel.tank import TankParams
from akkudoktoreos.optimization.request.devices import latest_value
from akkudoktoreos.optimization.solutionmodel import PlanningWarning

WATER_HEATER_TEMPERATURE_MISSING = "water_heater_temperature_missing"


def water_heater_fields(
    settings: Optional[WaterHeaterSettings], start_c: Optional[float], slot_hours: np.ndarray
) -> dict[str, Any]:
    """Return the planning problem fields of the water heater; empty if it is not planned.

    Args:
        settings: The water heater configuration, or None.
        start_c: Tank temperature at the start of the horizon [°C], or None if unknown.
        slot_hours: Length of each planned slot [h].

    Returns:
        Keyword arguments for ``PlanningProblem``; empty if the heater is off or the
        temperature is unknown.
    """
    if settings is None or not settings.enabled or start_c is None:
        return {}
    level1, level2 = settings.power_w_two_phase, settings.power_w_three_phase
    hours = np.asarray(slot_hours, dtype=float)
    return {
        "heater_enabled": True,
        "heater_level1_wh": level1 * hours,
        "heater_level2_wh": level2 * hours,
        "tank": TankParams(
            start_c=start_c,
            volume_l=settings.tank_volume_l,
            level_power_w=settings.level_power_w(),
            efficiency=settings.efficiency,
            min_c=settings.temperature_min_c,
            target_c=settings.target_temperature_c,
            max_c=settings.temperature_max_c,
            loss_w_per_k=settings.loss_w_per_k,
            ambient_c=settings.ambient_c,
        ),
    }


async def water_heater_temperature(
    measurement: Any,
    settings: Optional[WaterHeaterSettings],
    observation: Any,
    max_age_seconds: int,
) -> tuple[Optional[float], list[PlanningWarning]]:
    """Read the tank temperature from its measurement key.

    Args:
        measurement: Measurement provider with ``key_to_lists``.
        settings: The water heater configuration, or None.
        observation: Observation time of the run.
        max_age_seconds: Oldest measurement that still counts [s].

    Returns:
        The temperature [°C] or None, and the warnings of the read.
    """
    if settings is None or not settings.enabled:
        return None, []
    key = settings.temperature_measurement_key
    device = [settings.device_id]
    if not key:
        return None, [
            PlanningWarning(
                code=WATER_HEATER_TEMPERATURE_MISSING,
                message="The water heater has no temperature_measurement_key; not planned.",
                devices=device,
            )
        ]
    dates, values = await measurement.key_to_lists(
        key=key,
        start_datetime=observation.subtract(seconds=max_age_seconds),
        end_datetime=observation.add(seconds=1),
        dropna=False,
    )
    latest = latest_value(dates, values, observation)
    if latest is None or not math.isfinite(float(latest[1])):
        return None, [
            PlanningWarning(
                code=WATER_HEATER_TEMPERATURE_MISSING,
                message=f"No fresh tank temperature under {key}; the water heater is not planned.",
                devices=device,
            )
        ]
    date, value = latest
    if observation.timestamp() - date.timestamp() > max_age_seconds:
        return None, [
            PlanningWarning(
                code=WATER_HEATER_TEMPERATURE_MISSING,
                message=f"The tank temperature under {key} is older than the limit; not planned.",
                devices=device,
            )
        ]
    return float(value), []
