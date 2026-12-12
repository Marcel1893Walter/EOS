"""Growatt switch inputs of the planning problem.

The switch is off by default, so an unchanged problem must behave as before. When enabled,
the Growatt part of the PV must be given per slot and cannot exceed the total PV. All
expected values are set by hand.
"""

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem


def _problem(**update) -> PlanningProblem:
    values = {
        "slot_duration_h": 1.0,
        "pv_wh": np.array([1000.0, 2000.0]),
        "load_wh": np.zeros(2),
        "import_price_per_wh": np.full(2, 3e-4),
        "feed_in_tariff_per_wh": np.full(2, 8e-5),
        "inverters": (InverterParams(1e6, None),),
    }
    return PlanningProblem(**{**values, **update})


def test_switch_is_off_by_default_and_ignores_growatt_fields():
    problem = _problem()
    assert problem.growatt_switch_enabled is False
    assert len(problem.pv_growatt_wh) == 0
    assert len(problem.growatt_feed_in_tariff_per_wh) == 0


def test_enabled_switch_needs_growatt_series_per_slot():
    with pytest.raises(ValueError, match="pv_growatt_wh must have 2 values"):
        _problem(growatt_switch_enabled=True, growatt_feed_in_tariff_per_wh=np.full(2, 1.1e-4))


def test_enabled_switch_needs_growatt_tariff_per_slot():
    with pytest.raises(ValueError, match="growatt_feed_in_tariff_per_wh must have 2 values"):
        _problem(
            growatt_switch_enabled=True,
            pv_growatt_wh=np.array([300.0, 400.0]),
        )


def test_growatt_pv_cannot_exceed_total_pv():
    with pytest.raises(ValueError, match="cannot exceed"):
        _problem(
            growatt_switch_enabled=True,
            pv_growatt_wh=np.array([1500.0, 400.0]),
            growatt_feed_in_tariff_per_wh=np.full(2, 1.1e-4),
        )


def test_valid_enabled_switch_is_accepted():
    problem = _problem(
        growatt_switch_enabled=True,
        pv_growatt_wh=np.array([300.0, 400.0]),
        growatt_feed_in_tariff_per_wh=np.full(2, 1.1e-4),
    )
    assert problem.growatt_switch_enabled is True
    np.testing.assert_allclose(problem.pv_growatt_wh, [300.0, 400.0])
