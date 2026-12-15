"""Water heater inputs of the planning problem (heater level per slot).

The heater is off by default. A level 1 or 2 adds its energy per slot to the load the kernel
sees. The level must be 0, 1 or 2 per slot and needs the heater to be enabled. All expected
values are set by hand.
"""

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.settings.waterheatersettings import WaterHeaterSettings
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import _kernel_arguments, heater_load_wh
from akkudoktoreos.optimization.kernel.tank import TankParams
from akkudoktoreos.optimization.request.watertank import water_tank_info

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


def _heated(state: list[float], **update) -> PlanningProblem:
    values = {
        "heater_enabled": True,
        "heater_level1_wh": np.full(2, 1500.0),
        "heater_level2_wh": np.full(2, 3000.0),
        "heater_state": np.array(state),
    }
    values.update(update)
    return _problem(**values)


def test_heater_is_off_by_default() -> None:
    problem = _problem()
    assert problem.heater_enabled is False
    assert problem.heater_state is None
    assert np.all(heater_load_wh(problem) == 0.0)


def test_no_decision_leaves_the_load_unchanged() -> None:
    problem = _problem(
        heater_enabled=True,
        heater_level1_wh=np.full(2, 1500.0),
        heater_level2_wh=np.full(2, 3000.0),
    )
    assert np.all(heater_load_wh(problem) == 0.0)


def test_each_level_adds_its_own_energy() -> None:
    problem = _heated([1.0, 2.0])
    assert np.allclose(heater_load_wh(problem), [1500.0, 3000.0])
    assert np.allclose(_kernel_arguments(problem)[LOAD_INDEX], [2000.0, 3500.0])


def test_decision_needs_heater_enabled() -> None:
    with pytest.raises(ValueError, match="heater_state needs heater_enabled"):
        _problem(heater_state=np.array([1.0, 0.0]))


def test_decision_length_must_match_slots() -> None:
    with pytest.raises(ValueError, match="heater_state must have 2 values"):
        _heated([1.0])


def test_decision_values_must_be_levels() -> None:
    with pytest.raises(ValueError, match="must be 0, 1 or 2"):
        _heated([0.5, 0.0])


def test_enabled_heater_needs_energy_per_slot() -> None:
    with pytest.raises(ValueError, match="heater_level1_wh must have 2 values"):
        _problem(heater_enabled=True, heater_level1_wh=np.array([1500.0]))


def test_negative_heater_energy_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        _problem(
            heater_enabled=True,
            heater_level1_wh=np.array([1500.0, -1.0]),
            heater_level2_wh=np.full(2, 3000.0),
        )


def test_tank_is_not_blocked_by_pv_surplus() -> None:
    settings = WaterHeaterSettings(
        enabled=True, device_id="Heizstab", power_w_two_phase=1500.0, power_w_three_phase=3000.0,
        tank_volume_l=261.0, efficiency=1.0, loss_w_per_k=2.5, ambient_c=20.0,
        temperature_min_c=10.0, temperature_max_c=75.0, target_temperature_c=65.0,
        gas_cost_per_kwh_heat=0.149,
    )
    info = water_tank_info(
        settings, 40.0, 1.0, 1.0, 4,
        pv_wh=np.zeros(4), load_wh=np.zeros(4),
        import_price_per_wh=np.array([3.8e-4, 1e-4, 3.8e-4, 3.8e-4]),
    )
    assert info is not None
    # No slot is blocked: the optimizer chooses per slot by cost, not by PV surplus.
    assert info.params.blocked is None or not any(info.params.blocked.tolist())
