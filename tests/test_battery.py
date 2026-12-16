import numpy as np
import pytest

from battery_rl.battery import CHARGE, DISCHARGE, IDLE, BatteryParams, apply_action, profit


def test_charge_then_discharge_loses_energy_to_efficiency(battery):
    soc, bought, _ = apply_action(battery, 0.0, CHARGE)
    assert bought == pytest.approx(1.0)
    assert soc == pytest.approx(0.93)
    soc, _, sold = apply_action(battery, soc, DISCHARGE)
    assert soc == pytest.approx(0.0)
    assert sold == pytest.approx(0.93 * 0.93)


def test_actions_are_clipped_to_physical_limits(battery):
    assert apply_action(battery, battery.capacity_mwh, CHARGE) == (battery.capacity_mwh, 0.0, 0.0)
    assert apply_action(battery, 0.0, DISCHARGE) == (0.0, 0.0, 0.0)
    assert apply_action(battery, 1.2, IDLE) == (1.2, 0.0, 0.0)


def test_state_of_charge_never_leaves_bounds(battery):
    rng = np.random.default_rng(0)
    soc = 0.0
    for direction in rng.integers(-1, 2, 2000):
        soc, bought, sold = apply_action(battery, soc, int(direction))
        assert -1e-9 <= soc <= battery.capacity_mwh + 1e-9
        assert bought >= 0 and sold >= 0 and bought * sold == 0


def test_profit_counts_wear_in_both_directions(battery):
    assert profit(battery, 100.0, 0.0, 1.0) == pytest.approx(95.0)
    assert profit(battery, 100.0, 1.0, 0.0) == pytest.approx(-105.0)
    assert profit(battery, -20.0, 1.0, 0.0) == pytest.approx(15.0)  # paid to charge


@pytest.mark.parametrize("bad", [{"capacity_mwh": 0}, {"eta_charge": 1.2}, {"soc_init_frac": 2}])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        BatteryParams(**bad)
