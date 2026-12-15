"""Share of the full power the heater runs, per slot.

The optimizer plans heat between the levels, so a planned heat is a share of the slot at full
power. The share is the heat divided by the full power and stays between 0 and 1. Expected
values are set by hand.
"""

import numpy as np

from akkudoktoreos.optimization.solution import heater_share


def test_planned_heat_between_the_levels_is_a_share_of_full_power():
    share = heater_share(np.array([194.0, 625.0, 1250.0]), np.full(3, 1250.0))
    np.testing.assert_allclose(share, [194.0 / 1250.0, 0.5, 1.0])


def test_heat_above_full_power_is_capped_at_one():
    share = heater_share(np.array([1400.0]), np.array([1250.0]))
    np.testing.assert_allclose(share, [1.0])


def test_slot_without_full_power_has_no_share():
    share = heater_share(np.array([300.0]), np.array([0.0]))
    np.testing.assert_allclose(share, [0.0])
