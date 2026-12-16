import numpy as np
import pytest

from battery_rl.baselines import (
    clock_rule,
    forecast_then_optimise,
    perfect_foresight,
    run_discrete_policy,
    solve_schedule,
)
from battery_rl.battery import BatteryParams
from battery_rl.forecast import RidgeForecaster, naive_forecast


def test_flat_prices_mean_no_trading(battery):
    c, d, _ = solve_schedule(np.full(48, 80.0), battery)
    assert c.sum() == pytest.approx(0, abs=1e-7) and d.sum() == pytest.approx(0, abs=1e-7)


def test_two_price_example_matches_hand_calculation():
    # Lossless, wear-free 1 MW / 1 MWh battery: buy at 10, sell at 110.
    p = BatteryParams(
        capacity_mwh=1, power_mw=1, eta_charge=1, eta_discharge=1, degradation_eur_per_mwh=0
    )
    prices = np.array([10.0, 110.0])
    c, d, s = solve_schedule(prices, p)
    assert c == pytest.approx([1, 0]) and d == pytest.approx([0, 1]) and s == pytest.approx([1, 0])
    assert float(prices @ (d - c)) == pytest.approx(100.0)


def test_spread_smaller_than_losses_is_not_traded(battery):
    # Buying at 100 and selling at 110 loses money after 86.5 % round trip and wear.
    c, d, _ = solve_schedule(np.array([100.0, 110.0] * 12), battery)
    assert c.sum() == pytest.approx(0, abs=1e-7) and d.sum() == pytest.approx(0, abs=1e-7)


def test_schedule_respects_all_limits(data, battery):
    t = perfect_foresight(data, battery, data.day_range(None, None))
    assert t.soc.min() >= -1e-7 and t.soc.max() <= battery.capacity_mwh + 1e-7
    assert (t.bought + t.sold).max() <= battery.max_energy_per_step + 1e-7


def test_no_strategy_beats_perfect_foresight(data, battery):
    """The property that makes the benchmark meaningful."""
    days = data.day_range(None, None)
    best = perfect_foresight(data, battery, days).hourly_profit(battery).sum()
    rng = np.random.default_rng(1)
    rivals = [
        forecast_then_optimise(data, battery, days, naive_forecast, "naive"),
        forecast_then_optimise(data, battery, days, RidgeForecaster(), "ridge"),
        clock_rule(data, battery, days, days),
        run_discrete_policy(data, battery, days, lambda *_: int(rng.integers(-1, 2)), "random"),
    ]
    for rival in rivals:
        assert rival.hourly_profit(battery).sum() <= best + 1e-6


def test_executed_forecast_schedule_is_physically_consistent(data, battery):
    t = forecast_then_optimise(data, battery, data.day_range(None, None), naive_forecast, "naive")
    soc = battery.soc_init_mwh
    for bought, sold, recorded in zip(t.bought, t.sold, t.soc, strict=True):
        soc += battery.eta_charge * bought - sold / battery.eta_discharge
        assert soc == pytest.approx(recorded, abs=1e-6)
