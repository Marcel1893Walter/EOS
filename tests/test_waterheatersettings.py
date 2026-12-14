"""Tests for the phase-selectable electric water heater settings."""

import pytest
from pydantic import ValidationError

from akkudoktoreos.devices.settings.waterheatersettings import WaterHeaterSettings


def _settings(**overrides: object) -> WaterHeaterSettings:
    values: dict[str, object] = {
        "enabled": True,
        "phases": 2,
        "power_w_two_phase": 2000.0,
        "power_w_three_phase": 3000.0,
        "tank_volume_l": 261.0,
    }
    values.update(overrides)
    return WaterHeaterSettings.model_validate(values)


def test_two_phase_selects_two_phase_power() -> None:
    assert _settings(phases=2).max_electric_power_w() == 2000.0


def test_three_phase_selects_three_phase_power() -> None:
    assert _settings(phases=3).max_electric_power_w() == 3000.0


def test_invalid_phase_count_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(phases=1)


def test_enabled_requires_power_for_selected_phases() -> None:
    with pytest.raises(ValidationError):
        _settings(phases=3, power_w_three_phase=0.0)


def test_disabled_allows_zero_power() -> None:
    settings = _settings(enabled=False, power_w_two_phase=0.0, power_w_three_phase=0.0)
    assert settings.max_electric_power_w() == 0.0


def test_temperatures_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        _settings(target_temperature_c=80.0)


def test_stored_heat_matches_water_capacity() -> None:
    # 261 kg water, 10 K: 261 * 4186 * 10 J = 10.92 MJ = 3.034 kWh
    settings = _settings()
    assert settings.stored_heat_kwh(40.0, 50.0) == pytest.approx(3.034, rel=1e-3)


def test_no_heat_needed_when_already_at_target() -> None:
    assert _settings().stored_heat_kwh(65.0, 65.0) == 0.0


def test_electric_energy_includes_efficiency() -> None:
    settings = _settings(efficiency=0.5)
    assert settings.electric_energy_kwh(40.0, 50.0) == pytest.approx(
        settings.stored_heat_kwh(40.0, 50.0) * 2
    )


def test_runtime_depends_on_phase_mode() -> None:
    two = _settings(phases=2).runtime_hours(40.0, 65.0)
    three = _settings(phases=3).runtime_hours(40.0, 65.0)
    assert two > three
    assert two / three == pytest.approx(3000.0 / 2000.0)
