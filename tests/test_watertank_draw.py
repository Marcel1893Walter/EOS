"""Tests of the hot water draw, the day reserve and the hard minimum of the water tank."""

import numpy as np
import pytest

from akkudoktoreos.devices.settings.waterheatersettings import (
    DEFAULT_DRAW_PROFILE_KWH_H,
    WaterHeaterSettings,
)
from akkudoktoreos.optimization.request.watertank import water_tank_device


def _settings(**overrides) -> WaterHeaterSettings:
    values = dict(
        enabled=True,
        device_id="Heizstab",
        power_w_two_phase=1500.0,
        power_w_three_phase=3000.0,
        tank_volume_l=261.0,
        efficiency=1.0,
        loss_w_per_k=2.5,
        ambient_c=20.0,
        target_temperature_c=65.0,
    )
    values.update(overrides)
    return WaterHeaterSettings(**values)


def test_default_minimum_is_hard_37() -> None:
    assert WaterHeaterSettings.model_fields["temperature_min_c"].default == 37.0


def test_without_hours_no_draw_and_hard_minimum_everywhere() -> None:
    device = water_tank_device(_settings(), 50.0, np.ones(4))
    assert np.allclose(device.params.outdoor_c, 20.0)
    assert np.allclose(device.params.comfort_min_c, 37.0)


def test_draw_enters_as_colder_outdoor_temperature() -> None:
    settings = _settings()
    hours = np.array([0, 7, 12, 13])
    device = water_tank_device(settings, 50.0, np.ones(4), hours_of_day=hours)
    expected_draw_w = np.array(DEFAULT_DRAW_PROFILE_KWH_H)[hours] * 1000.0
    assert np.allclose(device.params.outdoor_c, 20.0 - expected_draw_w / 2.5)


def test_draw_cools_the_tank_in_one_slot() -> None:
    """With no heat, a 1 kWh draw lowers the tank more than no draw does."""
    settings = _settings(draw_profile_kwh_h=[1.0] * 24)
    with_draw = water_tank_device(settings, 50.0, np.ones(1), hours_of_day=np.array([7]))
    without = water_tank_device(settings, 50.0, np.ones(1))
    a = with_draw.params.dynamics_a[0, 0, 0]
    b = with_draw.params.dynamics_b[0, 0]
    e = with_draw.params.dynamics_e[0, 0]
    t_with = a * 50.0 + e * with_draw.params.outdoor_c[0]
    t_without = a * 50.0 + e * without.params.outdoor_c[0]
    assert t_with < t_without
    assert t_with == pytest.approx(t_without - b * 1000.0)


def test_day_reserve_raises_minimum_inside_window_only() -> None:
    settings = _settings(day_reserve_c=50.0, day_reserve_start_h=6, day_reserve_end_h=22)
    hours = np.array([5, 6, 21, 22])
    device = water_tank_device(settings, 50.0, np.ones(4), hours_of_day=hours)
    assert device.params.comfort_min_c.tolist() == [37.0, 50.0, 50.0, 37.0]
    assert [band.min_temperature_c for band in device.bands] == [37.0, 50.0, 50.0, 37.0]


def test_draw_needs_heat_loss() -> None:
    with pytest.raises(ValueError):
        water_tank_device(
            _settings(loss_w_per_k=0.0, draw_profile_kwh_h=[1.0] * 24),
            50.0,
            np.ones(1),
            hours_of_day=np.array([7]),
        )


def test_reserve_must_lie_between_minimum_and_target() -> None:
    with pytest.raises(ValueError):
        _settings(day_reserve_c=70.0)
    with pytest.raises(ValueError):
        _settings(day_reserve_c=30.0)
