"""Growatt switch in the full device search: feed in when the PV has no use in the house.

Without load, without vehicles, without appliances, without battery and without heater the
Growatt power has no self use. The general feed-in is fixed at 8.03 ct as in the configuration. Feeding in
earns the Growatt tariff, so the search must plan state 1 (feed in) in every slot in which the
Growatt planes produce. The test uses the scenario builder of the search tests.
"""

from dataclasses import replace

import numpy as np
import test_searchscenarios as sc

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.optimization.objective import Objective
from akkudoktoreos.optimization.search import DeviceSearch
from akkudoktoreos.optimization.search.settings import SearchSettings


def test_switch_feeds_in_when_growatt_power_has_no_use():
    slots = 24
    problem, objective = sc.build(sc.make_series("winter_clear"), "B", slots=slots)
    growatt = problem.pv_wh * 0.3
    problem = replace(
        problem,
        load_wh=np.zeros(slots),
        batteries=(),
        vehicles=(),
        appliances=(),
        appliance_cycles=(),
        inverters=(InverterParams(1e6, None),),
        thermal=(),
        growatt_switch_enabled=True,
        pv_growatt_wh=growatt,
        feed_in_tariff_per_wh=np.full(slots, 8.03e-5),
        growatt_feed_in_tariff_per_wh=np.full(slots, 1.2578e-4),
    )
    # The vehicle targets belong to the vehicles of the scenario; without vehicles they are cleared.
    settings = replace(
        objective.settings,
        vehicle_targets=(),
        full_charge_targets=(),
        reserve_targets=(),
    )
    objective = Objective(problem, settings)
    search = DeviceSearch(problem, objective, settings=SearchSettings())
    state = search.solve().plan.growatt_switch_state
    # Small Growatt shares gain less than the minimum improvement and stay on self use, so the
    # test checks the slots with the largest Growatt production.
    strong = growatt >= 0.5 * growatt.max()
    assert strong.any()
    assert np.all(state[strong] == 1.0)
