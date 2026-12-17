"""The gas alternative of the heat solver: it heats only where it is cheaper, drawing no power."""

from dataclasses import replace

import numpy as np
import pytest
from test_thermalsearch import band, small_house

from akkudoktoreos.optimization.objective import ObjectiveSettings
from akkudoktoreos.optimization.search import heatplan

COP = 3.0
ELECTRIC_PRICE_PER_WH = 3e-4


def _solve(
    gas_cost_per_wh: float | None, *, gas: bool, start_c: float = 21.5
) -> tuple[np.ndarray, np.ndarray]:
    slots = 8
    problem, _ = small_house(
        slots,
        -8.0,
        [band(21.0, 23.0)] * slots,
        np.full(slots, ELECTRIC_PRICE_PER_WH),
        temperature=[start_c, start_c],
    )
    unit = replace(problem.thermal[0], terminal_alt_heat_cost_per_wh=gas_cost_per_wh)
    levels, counts = heatplan.heat_levels(unit)
    # Synthetic house cost: the electric energy of each level at a fixed coefficient of performance.
    hours = unit.slot_hours
    electric_wh = levels / COP * hours[:, None]
    curve = np.stack([electric_wh * ELECTRIC_PRICE_PER_WH, electric_wh * ELECTRIC_PRICE_PER_WH], axis=2)
    settings = ObjectiveSettings().thermal
    found = heatplan.plan_heat(
        unit,
        levels,
        counts,
        curve,
        comfort_price=settings.comfort_eur_per_kh,
        protection_price=settings.protection_eur_per_kh,
        heat_value_per_wh=0.0,
        gas=gas,
    )
    assert found is not None
    heat, _, gas_heat = found
    return heat, gas_heat


def test_gas_heats_when_it_is_cheaper_than_electricity() -> None:
    """With the gas Wh far cheaper than the electric Wh of the same heat, gas carries the heat."""
    heat, gas_heat = _solve(1e-6, gas=True)
    assert gas_heat.sum() > 0.0
    assert gas_heat.sum() > heat.sum()


def test_gas_stays_off_when_it_is_dearer_than_electricity() -> None:
    """Electricity heats for 1e-4 EUR per Wh of heat here; dearer gas must stay at zero.

    The room starts inside its band: below the comfort minimum the electric table cannot
    refill the room in the first slot, and the comfort penalty then rightly buys gas.
    """
    _, gas_heat = _solve(1e-3, gas=True)
    assert np.allclose(gas_heat, 0.0)


def test_gas_is_ignored_without_the_switch() -> None:
    """Without ``gas=True`` the solver keeps its old behaviour: no gas heat at all."""
    _, gas_heat = _solve(1e-6, gas=False)
    assert np.allclose(gas_heat, 0.0)


def test_gas_is_ignored_without_an_alternative_cost() -> None:
    """A unit without an alternative heat cost has no gas option, even if asked."""
    _, gas_heat = _solve(None, gas=True)
    assert np.allclose(gas_heat, 0.0)


def test_gas_heat_is_priced_per_wh_of_heat() -> None:
    """The gas cost of a plan is its gas heat in Wh times the alternative price per Wh."""
    from dataclasses import replace as dc_replace

    from akkudoktoreos.optimization.kernel import Plan
    from akkudoktoreos.optimization.objective import Objective

    slots = 8
    problem, _ = small_house(
        slots,
        -8.0,
        [band(21.0, 23.0)] * slots,
        np.full(slots, ELECTRIC_PRICE_PER_WH),
        temperature=[21.5, 21.5],
    )
    price = 1e-4
    unit = replace(problem.thermal[0], terminal_alt_heat_cost_per_wh=price)
    problem = dc_replace(problem, thermal=(unit,))
    objective = Objective(problem, ObjectiveSettings())
    plan = Plan.idle(problem)
    plan.thermal_gas_w[0, :] = 100.0
    expected = float(np.sum(100.0 * unit.slot_hours)) * price
    assert objective.thermal_gas_eur(plan) == pytest.approx(expected)
    assert objective.thermal_gas_eur(Plan.idle(problem)) == pytest.approx(0.0)
