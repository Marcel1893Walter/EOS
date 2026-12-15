"""Growatt switch economics: self use beats feed-in when the house needs the Growatt power.

Growatt planes produce 1000 Wh per slot and the house draws 1000 Wh per slot. With self use
the Growatt power covers the load directly. The planner only counts the direct share of an hour
(see calculate_expected_direct_consumption), so some power still crosses the grid. With feed in
the Growatt power earns the Growatt tariff, but the load has to be imported at the grid price.
The expected values are set by hand: grid 0.389 EUR/kWh, Growatt tariff 0.1258 EUR/kWh.
Balance is a cost, so the lower balance is the better state.
"""

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import simulate

GRID_PER_WH = 0.389 / 1000.0
GROWATT_PER_WH = 0.1258 / 1000.0
PV_GROWATT = np.array([1000.0, 1000.0])


def _problem(state: np.ndarray) -> PlanningProblem:
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=PV_GROWATT.copy(),
        load_wh=np.array([1000.0, 1000.0]),
        import_price_per_wh=np.full(2, GRID_PER_WH),
        feed_in_tariff_per_wh=np.full(2, 8.03e-5),
        inverters=(InverterParams(1e6, None),),
        growatt_switch_enabled=True,
        pv_growatt_wh=PV_GROWATT.copy(),
        growatt_feed_in_tariff_per_wh=np.full(2, GROWATT_PER_WH),
        growatt_switch_state=state,
    )


def _empty_plan() -> Plan:
    return Plan(
        battery_grid_charge=np.zeros((0, 2)),
        battery_discharge_limit=np.zeros((0, 2)),
        battery_pv_charge=np.zeros((0, 2)),
        battery_export=np.zeros((0, 2)),
        vehicle_charge=np.zeros((0, 2)),
        appliance_starts=np.full((0, 1), -1, dtype=np.int64),
    )


def test_feed_in_costs_the_imported_load_minus_the_growatt_tariff():
    result = simulate(_problem(np.ones(2)), _empty_plan())
    expected = 2000.0 * GRID_PER_WH - 2000.0 * GROWATT_PER_WH
    assert result.total_balance_eur == pytest.approx(expected)


def test_self_use_is_cheaper_than_feed_in_when_the_house_needs_the_power():
    self_use = simulate(_problem(np.zeros(2)), _empty_plan())
    feed_in = simulate(_problem(np.ones(2)), _empty_plan())
    assert self_use.total_balance_eur < feed_in.total_balance_eur
