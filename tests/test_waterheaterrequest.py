"""Water heater fields of the planning request. Expected values set by hand."""

import numpy as np

from akkudoktoreos.devices.settings.waterheatersettings import WaterHeaterSettings
from akkudoktoreos.optimization.request.waterheater import water_heater_fields


def _settings(**update: object) -> WaterHeaterSettings:
    values: dict[str, object] = {
        "enabled": True,
        "power_w_two_phase": 1500.0,
        "power_w_three_phase": 3000.0,
        "tank_volume_l": 261.0,
    }
    values.update(update)
    return WaterHeaterSettings.model_validate(values)


def test_no_fields_when_the_heater_is_off_or_unconfigured() -> None:
    hours = np.ones(2)
    assert water_heater_fields(None, 40.0, hours) == {}
    assert water_heater_fields(_settings(enabled=False), 40.0, hours) == {}
    assert water_heater_fields(_settings(), None, hours) == {}


def test_fields_hold_the_energy_of_both_levels_per_slot() -> None:
    hours = np.array([0.5, 1.0])
    fields = water_heater_fields(_settings(), 40.0, hours)
    assert fields["heater_enabled"] is True
    assert fields["heater_level1_wh"].tolist() == [750.0, 1500.0]
    assert fields["heater_level2_wh"].tolist() == [1500.0, 3000.0]
    assert fields["tank"].level_power_w == (0.0, 1500.0, 3000.0)
    assert fields["tank"].start_c == 40.0


def test_tank_limits_come_from_the_settings() -> None:
    settings = _settings(temperature_min_c=30.0, target_temperature_c=60.0, temperature_max_c=70.0)
    tank = water_heater_fields(settings, 40.0, np.ones(1))["tank"]
    assert (tank.min_c, tank.target_c, tank.max_c) == (30.0, 60.0, 70.0)
    assert tank.volume_l == 261.0


def test_loss_and_ambient_come_from_the_settings() -> None:
    tank = water_heater_fields(_settings(loss_w_per_k=2.5, ambient_c=18.0), 40.0, np.ones(1))["tank"]
    assert tank.loss_w_per_k == 2.5
    assert tank.ambient_c == 18.0


def test_loss_defaults_to_zero() -> None:
    tank = water_heater_fields(_settings(), 40.0, np.ones(1))["tank"]
    assert tank.loss_w_per_k == 0.0
