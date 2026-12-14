"""Single-node tank simulation with a fixed heater decision. Expected values set by hand."""

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.tank import WH_PER_K_PER_LITRE, simulate_tank


def test_one_hour_at_3000_w_heats_261_litres_by_expected_kelvin() -> None:
    # 261 l, 3000 W, 85 % efficiency, no losses: 2550 Wh / (261 * 4.186 / 3.6) K
    result = simulate_tank(
        start_c=40.0, volume_l=261.0, heater_power_w=3000.0, efficiency=0.85,
        state=np.array([1.0]), slot_hours=np.array([1.0]), max_c=75.0,
    )
    expected = 40.0 + 2550.0 / (261.0 * WH_PER_K_PER_LITRE)
    assert result.temperature_c[1] == pytest.approx(expected)
    assert result.electric_wh[0] == pytest.approx(3000.0)
    assert result.heat_wh[0] == pytest.approx(2550.0)


def test_off_keeps_temperature_without_losses() -> None:
    result = simulate_tank(
        start_c=50.0, volume_l=100.0, heater_power_w=3000.0, efficiency=0.85,
        state=np.zeros(3), slot_hours=np.ones(3), max_c=75.0,
    )
    assert np.allclose(result.temperature_c, 50.0)
    assert np.all(result.electric_wh == 0.0)


def test_thermostat_stops_heater_at_maximum() -> None:
    result = simulate_tank(
        start_c=75.0, volume_l=100.0, heater_power_w=3000.0, efficiency=0.85,
        state=np.ones(2), slot_hours=np.ones(2), max_c=75.0,
    )
    assert np.all(result.electric_wh == 0.0)
    assert np.allclose(result.temperature_c, 75.0)


def test_losses_cool_the_tank_when_heater_is_off() -> None:
    result = simulate_tank(
        start_c=60.0, volume_l=100.0, heater_power_w=3000.0, efficiency=0.85,
        state=np.zeros(2), slot_hours=np.ones(2), max_c=75.0,
        loss_w_per_k=2.0, ambient_c=20.0,
    )
    assert result.temperature_c[1] < 60.0
    assert result.temperature_c[2] < result.temperature_c[1]


def test_decision_must_be_binary() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        simulate_tank(
            start_c=40.0, volume_l=100.0, heater_power_w=3000.0, efficiency=0.85,
            state=np.array([0.5]), slot_hours=np.ones(1), max_c=75.0,
        )


def test_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="same length"):
        simulate_tank(
            start_c=40.0, volume_l=100.0, heater_power_w=3000.0, efficiency=0.85,
            state=np.ones(2), slot_hours=np.ones(1), max_c=75.0,
        )
