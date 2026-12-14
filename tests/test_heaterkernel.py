"""Water heater inputs of the planning problem (fixed on/off decision per slot).

The heater is off by default. When a decision is given, its energy per slot is added to
the load the kernel sees. The decision must be 0 or 1 per slot and needs the heater to be
enabled. All expected values are set by hand.
"""

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import _kernel_arguments, heater_load_wh

LOAD_INDEX = 2  # position of the load in the kernel arguments


def _problem(**update) -> PlanningProblem:
    values = {
        "slot_duration_h": 1.0,
        "pv_wh": np.array([1000.0, 2000.0]),
        "load_wh": np.array([500.0, 500.0]),
        "import_price_per_wh": np.full(2, 3e-4),
        "feed_in_tariff_per_wh": np.full(2, 8e-5),
        "inverters": (InverterParams(1e6, None),),
    }
    return PlanningProblem(**{**values, **update})


def test_heater_is_off_by_default() -> None:
    problem = _problem()
    assert problem.heater_enabled is False
    assert problem.heater_state is None
    assert np.all(heater_load_wh(problem) == 0.0)


def test_no_decision_leaves_the_load_unchanged() -> None:
    problem = _problem(heater_enabled=True, heater_power_wh=np.full(2, 3000.0))
    assert np.all(heater_load_wh(problem) == 0.0)


def test_on_slot_adds_heater_energy_to_the_load() -> None:
    problem = _problem(
        heater_enabled=True,
        heater_power_wh=np.full(2, 3000.0),
        heater_state=np.array([1.0, 0.0]),
    )
    assert np.allclose(heater_load_wh(problem), [3000.0, 0.0])
    args = _kernel_arguments(problem)
    assert np.allclose(args[LOAD_INDEX], [3500.0, 500.0])


def test_decision_needs_heater_enabled() -> None:
    with pytest.raises(ValueError, match="heater_state needs heater_enabled"):
        _problem(heater_state=np.array([1.0, 0.0]))


def test_decision_length_must_match_slots() -> None:
    with pytest.raises(ValueError, match="heater_state must have 2 values"):
        _problem(
            heater_enabled=True,
            heater_power_wh=np.full(2, 3000.0),
            heater_state=np.array([1.0]),
        )


def test_decision_values_must_be_binary() -> None:
    with pytest.raises(ValueError, match="must be 0 or 1"):
        _problem(
            heater_enabled=True,
            heater_power_wh=np.full(2, 3000.0),
            heater_state=np.array([0.5, 0.0]),
        )


def test_enabled_heater_needs_power_per_slot() -> None:
    with pytest.raises(ValueError, match="heater_power_wh must have 2 values"):
        _problem(heater_enabled=True, heater_power_wh=np.array([3000.0]))


def test_negative_heater_power_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        _problem(heater_enabled=True, heater_power_wh=np.array([3000.0, -1.0]))


def test_tank_plans_the_heater_decision_for_the_cheapest_slots() -> None:
    from akkudoktoreos.optimization.kernel.tank import TankParams

    problem = _problem(
        load_wh=np.zeros(4),
        pv_wh=np.zeros(4),
        import_price_per_wh=np.array([3e-4, 1e-4, 3e-4, 3e-4]),
        feed_in_tariff_per_wh=np.zeros(4),
        heater_enabled=True,
        heater_power_wh=np.full(4, 3000.0),
        tank=TankParams(
            start_c=40.0, volume_l=261.0, heater_power_w=3000.0, efficiency=0.85,
            min_c=30.0, target_c=48.0, max_c=75.0,
        ),
    )
    assert problem.heater_state is not None
    assert problem.heater_state.tolist() == [0.0, 1.0, 0.0, 0.0]
