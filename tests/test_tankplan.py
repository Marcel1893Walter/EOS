"""Heater level planner for the tank. Expected values set by hand."""

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.tankplan import InfeasibleTankPlanError, plan_tank_heater

LEVELS = (0.0, 1500.0, 3000.0)


def _plan(**update):
    values = {
        "start_c": 40.0, "volume_l": 261.0, "level_power_w": LEVELS, "efficiency": 1.0,
        "slot_hours": np.ones(6), "cost_per_wh": np.array([3e-4, 1e-4, 3e-4, 1e-4, 3e-4, 3e-4]),
        "min_c": 30.0, "target_c": 48.0, "max_c": 75.0,
    }
    values.update(update)
    return plan_tank_heater(**values)


def test_cheapest_slot_is_chosen_when_target_needs_heat() -> None:
    levels, result = _plan()
    assert result.temperature_c[-1] >= 48.0 - 1e-9
    assert levels[1] > 0
    assert np.count_nonzero(levels) <= 2


def test_no_heat_when_already_at_target() -> None:
    levels, _ = _plan(start_c=60.0, target_c=50.0)
    assert np.all(levels == 0.0)


def test_minimum_is_kept_even_when_expensive() -> None:
    levels, result = _plan(
        start_c=32.0, min_c=31.0, target_c=32.0,
        cost_per_wh=np.array([9e-4, 9e-4, 9e-4, 9e-4, 1e-4, 9e-4]),
        loss_w_per_k=3.0,
    )
    assert np.all(result.temperature_c[1:] >= 31.0 - 1e-9)


def test_levels_stay_within_the_known_range() -> None:
    levels, _ = _plan(target_c=70.0)
    assert set(levels.tolist()) <= {0.0, 1.0, 2.0}


def test_unreachable_target_is_reported() -> None:
    with pytest.raises(InfeasibleTankPlanError):
        _plan(target_c=74.0, slot_hours=np.full(1, 1.0), cost_per_wh=np.array([1e-4]))


def test_cost_must_match_slots() -> None:
    with pytest.raises(ValueError, match="one value per slot"):
        _plan(cost_per_wh=np.array([1e-4]))
