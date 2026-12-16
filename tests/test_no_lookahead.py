"""The agent, and every forecast, must be blind to prices not yet published.

Each test rebuilds the features from a price history in which day D and
everything after it has been replaced by garbage, and checks that whatever is
used to decide day D is unchanged.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from battery_rl.env import BatteryEnv
from battery_rl.features import PriceData, observation
from battery_rl.forecast import RidgeForecaster, naive_forecast


def _corrupt_from(data: PriceData, day: int) -> PriceData:
    prices = data.prices.copy()
    prices[day:] = np.random.default_rng(0).uniform(-500, 3000, prices[day:].shape)
    index_like = data.dates.repeat(24) + np.tile(np.arange(24), data.n_days).astype(
        "timedelta64[h]"
    )
    return PriceData.from_series(pd.Series(prices.ravel(), index=index_like))


@pytest.mark.parametrize("day", [20, 60, 100])
def test_observation_ignores_current_and_future_prices(data, day):
    corrupted = _corrupt_from(data, day)
    for hour in (0, 7, 23):
        np.testing.assert_allclose(
            observation(data, day, hour, 0.5), observation(corrupted, day, hour, 0.5), atol=1e-5
        )


@pytest.mark.parametrize("day", [50, 100])
def test_forecasts_ignore_current_and_future_prices(data, day):
    corrupted = _corrupt_from(data, day)
    np.testing.assert_allclose(naive_forecast(data, day), naive_forecast(corrupted, day))
    np.testing.assert_allclose(
        RidgeForecaster()(data, day), RidgeForecaster()(corrupted, day), atol=1e-6
    )


def test_env_observation_does_not_reveal_the_price_it_is_about_to_pay(data, battery):
    days = (30, 40)
    env_a = BatteryEnv(data, battery, days, random_start=False)
    env_b = BatteryEnv(_corrupt_from(data, 30), battery, days, random_start=False)
    obs_a, _ = env_a.reset()
    obs_b, _ = env_b.reset()
    np.testing.assert_allclose(obs_a, obs_b, atol=1e-5)


def test_features_are_finite_after_warm_up(data):
    lo, hi = data.day_range(None, None)
    assert np.isfinite(data.z_prev[lo:hi]).all() and np.isfinite(data.z_forecast[lo:hi]).all()
    assert replace(data).n_days == data.n_days
