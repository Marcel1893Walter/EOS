"""Tests for the electric water heater settings with two power levels."""

import pytest
from pydantic import ValidationError

from akkudoktoreos.devices.settings.waterheatersettings import WaterHeaterSettings


def _settings(**overrides: object) -> WaterHeaterSettings:
    values: dict[str, object] = {
        "enabled": True,
        "power_w_two_phase": 1500.0,
        "power_w_three_phase": 3000.0,
        "tank_volume_l": 261.0,
    }
    values.update(overrides)
    return WaterHeaterSettings.model_validate(values)


def test_level_powers_are_off_two_phase_three_phase() -> None:
    assert _settings().level_power_w() == (0.0, 1500.0, 3000.0)


def test_max_power_is_the_three_phase_power() -> None:
    assert _settings().max_electric_power_w() == 3000.0


def test_enabled_needs_at_least_one_power_level() -> None:
    with pytest.raises(ValidationError):
        _settings(power_w_two_phase=0.0, power_w_three_phase=0.0)


def test_disabled_allows_zero_power() -> None:
    settings = _settings(enabled=False, power_w_two_phase=0.0, power_w_three_phase=0.0)
    assert settings.max_electric_power_w() == 0.0


def test_temperatures_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        _settings(target_temperature_c=80.0)


def test_stored_heat_matches_water_capacity() -> None:
    # 261 kg water, 10 K: 261 * 4186 * 10 J = 10.92 MJ = 3.034 kWh
    assert _settings().stored_heat_kwh(40.0, 50.0) == pytest.approx(3.034, rel=1e-3)


def test_no_heat_needed_when_already_at_target() -> None:
    assert _settings().stored_heat_kwh(65.0, 65.0) == 0.0


def test_electric_energy_includes_efficiency() -> None:
    settings = _settings(efficiency=0.5)
    assert settings.electric_energy_kwh(40.0, 50.0) == pytest.approx(
        settings.stored_heat_kwh(40.0, 50.0) * 2
    )
