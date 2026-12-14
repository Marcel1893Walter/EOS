"""Single-node tank simulation with a heater level per slot. Expected values set by hand."""

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.tank import WH_PER_K_PER_LITRE, simulate_tank

LEVELS = (0.0, 1500.0, 3000.0)


def test_one_hour_at_3000_w_heats_261_litres_by_expected_kelvin() -> None:
    result = simulate_tank(
        start_c=40.0, volume_l=261.0, level_power_w=LEVELS, efficiency=1.0,
        state=np.array([2.0]), slot_hours=np.array([1.0]), max_c=75.0,
    )
    expected = 40.0 + 3000.0 / (261.0 * WH_PER_K_PER_LITRE)
    assert result.temperature_c[1] == pytest.approx(expected)
    assert result.electric_wh[0] == pytest.approx(3000.0)


def test_first_level_draws_its_own_power() -> None:
    result = simulate_tank(
        start_c=40.0, volume_l=261.0, level_power_w=LEVELS, efficiency=1.0,
        state=np.array([1.0]), slot_hours=np.array([1.0]), max_c=75.0,
    )
    assert result.electric_wh[0] == pytest.approx(1500.0)


def test_off_keeps_temperature_without_losses() -> None:
    result = simulate_tank(
        start_c=50.0, volume_l=100.0, level_power_w=LEVELS, efficiency=1.0,
        state=np.zeros(3), slot_hours=np.ones(3), max_c=75.0,
    )
    assert np.allclose(result.temperature_c, 50.0)
    assert np.all(result.electric_wh == 0.0)


def test_thermostat_stops_heater_at_maximum() -> None:
    result = simulate_tank(
        start_c=75.0, volume_l=100.0, level_power_w=LEVELS, efficiency=1.0,
        state=np.full(2, 2.0), slot_hours=np.ones(2), max_c=75.0,
    )
    assert np.all(result.electric_wh == 0.0)


def test_losses_cool_the_tank_when_heater_is_off() -> None:
    result = simulate_tank(
        start_c=60.0, volume_l=100.0, level_power_w=LEVELS, efficiency=1.0,
        state=np.zeros(2), slot_hours=np.ones(2), max_c=75.0,
        loss_w_per_k=2.0, ambient_c=20.0,
    )
    assert result.temperature_c[1] < 60.0
    assert result.temperature_c[2] < result.temperature_c[1]


def test_level_must_be_known() -> None:
    with pytest.raises(ValueError, match="0, 1 or 2"):
        simulate_tank(
            start_c=40.0, volume_l=100.0, level_power_w=LEVELS, efficiency=1.0,
            state=np.array([3.0]), slot_hours=np.ones(1), max_c=75.0,
        )


def test_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="same length"):
        simulate_tank(
            start_c=40.0, volume_l=100.0, level_power_w=LEVELS, efficiency=1.0,
            state=np.ones(2), slot_hours=np.ones(1), max_c=75.0,
        )
