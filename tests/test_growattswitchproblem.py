"""Growatt switch inputs of the planning problem.

The switch is off by default, so an unchanged problem must behave as before. When enabled,
the Growatt part of the PV must be given per slot and cannot exceed the total PV. All
expected values are set by hand.
"""

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import simulate, simulate_batch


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


PV_DEYE = np.array([1000.0, 2000.0])
PV_GROWATT = np.array([300.0, 400.0])
GROWATT_TARIFF = np.full(2, 1.1e-4)


def _switch_problem(state: np.ndarray | None = None) -> PlanningProblem:
    return _problem(
        pv_wh=PV_DEYE + PV_GROWATT,
        growatt_switch_enabled=True,
        pv_growatt_wh=PV_GROWATT,
        growatt_feed_in_tariff_per_wh=GROWATT_TARIFF,
        growatt_switch_state=state,
    )


def _empty_plan(slots: int) -> Plan:
    """A plan without batteries, vehicles, appliances or thermal devices."""
    return Plan(
        battery_grid_charge=np.zeros((0, slots)),
        battery_discharge_limit=np.zeros((0, slots)),
        battery_pv_charge=np.zeros((0, slots)),
        battery_export=np.zeros((0, slots)),
        vehicle_charge=np.zeros((0, slots)),
        appliance_starts=np.full((0, 1), -1, dtype=np.int64),
    )


def test_self_use_state_matches_problem_without_growatt_switch():
    plain = _problem(pv_wh=PV_DEYE + PV_GROWATT)
    switched = _switch_problem(np.zeros(2))
    plan = _empty_plan(2)
    expected = simulate(plain, plan)
    result = simulate(switched, plan)
    assert result.total_balance_eur == pytest.approx(expected.total_balance_eur)
    assert result.total_revenue_eur == pytest.approx(expected.total_revenue_eur)


def test_feed_in_state_books_growatt_revenue_once_and_leaves_battery_path():
    deye_only = _problem(pv_wh=PV_DEYE)
    switched = _switch_problem(np.ones(2))
    plan = _empty_plan(2)
    base = simulate(deye_only, plan)
    result = simulate(switched, plan)
    extra = float(np.sum(PV_GROWATT * GROWATT_TARIFF))
    assert result.total_revenue_eur == pytest.approx(base.total_revenue_eur + extra)
    assert result.total_balance_eur == pytest.approx(base.total_balance_eur - extra)


def test_batch_books_the_same_growatt_revenue_as_single_simulation():
    switched = _switch_problem(np.array([1.0, 0.0]))
    plan = _empty_plan(2)
    single = simulate(switched, plan)
    batch = simulate_batch(switched, [plan])
    assert batch.total_balance_eur[0] == pytest.approx(single.total_balance_eur)
    assert batch.total_revenue_eur[0] == pytest.approx(single.total_revenue_eur)


def test_switch_state_needs_enabled_switch_and_binary_values_per_slot():
    with pytest.raises(ValueError, match="needs growatt_switch_enabled"):
        _problem(growatt_switch_state=np.ones(2))
    with pytest.raises(ValueError, match="must have 2 values"):
        _switch_problem(np.ones(3))
    with pytest.raises(ValueError, match="only contain 0 or 1"):
        _switch_problem(np.array([0.5, 1.0]))


def test_plan_state_overrides_problem_state():
    problem = _switch_problem(np.zeros(2))
    plan = _empty_plan(2)
    plan.growatt_switch_state = np.ones(2)
    feed_in = simulate(_switch_problem(np.ones(2)), _empty_plan(2))
    result = simulate(problem, plan)
    assert result.total_revenue_eur == pytest.approx(feed_in.total_revenue_eur)
    assert result.total_balance_eur == pytest.approx(feed_in.total_balance_eur)


def test_plan_state_needs_enabled_switch_and_binary_values_per_slot():
    plan = _empty_plan(2)
    plan.growatt_switch_state = np.ones(2)
    with pytest.raises(ValueError, match="needs growatt_switch_enabled"):
        simulate(_problem(), plan)
    plan.growatt_switch_state = np.ones(3)
    with pytest.raises(ValueError, match="must have 2 values"):
        simulate(_switch_problem(), plan)
    plan.growatt_switch_state = np.array([2.0, 0.0])
    with pytest.raises(ValueError, match="only contain 0 or 1"):
        simulate(_switch_problem(), plan)


def test_batch_with_different_plan_states_matches_single_simulations():
    problem = _switch_problem()
    feed_in = _empty_plan(2)
    feed_in.growatt_switch_state = np.ones(2)
    self_use = _empty_plan(2)
    self_use.growatt_switch_state = np.zeros(2)
    batch = simulate_batch(problem, [feed_in, self_use])
    for position, plan in enumerate([feed_in, self_use]):
        single = simulate(problem, plan)
        assert batch.total_balance_eur[position] == pytest.approx(single.total_balance_eur)
        assert batch.total_revenue_eur[position] == pytest.approx(single.total_revenue_eur)


def test_plan_copy_keeps_its_switch_state():
    plan = _empty_plan(2)
    plan.growatt_switch_state = np.array([1.0, 0.0])
    copied = plan.copy()
    copied.growatt_switch_state[0] = 0.0
    assert plan.growatt_switch_state[0] == 1.0
