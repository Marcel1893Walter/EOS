"""Growatt switch in the device search: the switch is planned per slot.

The switch move only tries slots in which the Growatt planes produce, so the planned state
is 0 wherever they do not. Every flip goes through the guard, so the plan stays valid.
"""

from dataclasses import replace

import numpy as np
import test_searchscenarios as sc

from akkudoktoreos.optimization.objective import Objective
from akkudoktoreos.optimization.search import DeviceSearch
from akkudoktoreos.optimization.search.settings import SearchSettings


def test_switch_is_planned_only_where_growatt_produces():
    slots = 48
    problem, objective = sc.build(sc.make_series("winter_clear"), "B", slots=slots)
    growatt = problem.pv_wh * 0.3
    problem = replace(
        problem,
        growatt_switch_enabled=True,
        pv_growatt_wh=growatt,
        growatt_feed_in_tariff_per_wh=np.full(slots, 1.1e-4),
    )
    objective = Objective(problem, objective.settings)
    search = DeviceSearch(problem, objective, settings=SearchSettings())
    result = search.solve()
    state = result.plan.growatt_switch_state
    assert state is not None
    assert state.shape == (slots,)
    assert set(np.unique(state)).issubset({0.0, 1.0})
    assert np.all(state[growatt == 0.0] == 0.0)
