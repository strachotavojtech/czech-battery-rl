"""What the agent is allowed to know.

The day-ahead auction for delivery day D closes around noon on D-1. A trader
therefore commits a schedule for D knowing prices only up to the end of D-1
(those were published the day before). Every feature here is built from days
strictly before D, and ``tests/test_no_lookahead.py`` enforces that.

Prices drift a lot between regimes (2019 vs. the 2022 crisis), so price features
are expressed as z-scores against the trailing seven days rather than in EUR.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .forecast import HISTORY_DAYS, RidgeForecaster

N_SCALARS = 8
OBS_DIM = N_SCALARS + 48
Z_CLIP = 6.0


@dataclass(frozen=True)
class PriceData:
    """Prices as a (days x 24) matrix plus per-day features that use past days only."""

    dates: pd.DatetimeIndex
    prices: np.ndarray  # (n_days, 24) EUR/MWh
    mu: np.ndarray  # (n_days,) mean price over the previous 7 days
    sd: np.ndarray  # (n_days,) std of prices over the previous 7 days
    z_prev: np.ndarray  # (n_days, 24) yesterday's prices as z-scores
    z_forecast: np.ndarray  # (n_days, 24) ridge forecast of the day itself, z-scored
    weekend: np.ndarray  # (n_days,) bool
    weekend_next: np.ndarray  # (n_days,) bool, is the following day a weekend

    @classmethod
    def from_series(cls, hourly_local: pd.Series) -> PriceData:
        if len(hourly_local) % 24 != 0:
            raise ValueError("expected a whole number of 24-hour days")
        prices = hourly_local.to_numpy(dtype=np.float64).reshape(-1, 24)
        dates = pd.DatetimeIndex(hourly_local.index[::24])
        n = len(prices)
        mu = np.full(n, np.nan)
        sd = np.full(n, np.nan)
        z_prev = np.full((n, 24), np.nan)
        for i in range(HISTORY_DAYS, n):
            window = prices[i - HISTORY_DAYS : i]
            mu[i] = window.mean()
            sd[i] = max(window.std(), 1.0)
            z_prev[i] = (prices[i - 1] - mu[i]) / sd[i]
        partial = cls(
            dates=dates,
            prices=prices,
            mu=mu,
            sd=sd,
            z_prev=np.clip(z_prev, -Z_CLIP, Z_CLIP),
            z_forecast=np.full((n, 24), np.nan),
            weekend=np.asarray(dates.dayofweek >= 5),
            weekend_next=np.asarray((dates + pd.Timedelta(days=1)).dayofweek >= 5),
        )
        # The forecast for day i is made from days < i only, so it is as
        # legitimate an input as yesterday's prices.
        forecaster = RidgeForecaster()
        z_forecast = np.full((n, 24), np.nan)
        for i in range(2 * HISTORY_DAYS, n):
            z_forecast[i] = (forecaster(partial, i) - mu[i]) / sd[i]
        z_forecast[HISTORY_DAYS : 2 * HISTORY_DAYS] = partial.z_prev[
            HISTORY_DAYS : 2 * HISTORY_DAYS
        ]
        return replace(partial, z_forecast=np.clip(z_forecast, -Z_CLIP, Z_CLIP))

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def day_range(self, start: str | None, end: str | None) -> tuple[int, int]:
        """Half-open day-index range for dates in [start, end], skipping the warm-up days."""
        lo = 0 if start is None else int(self.dates.searchsorted(pd.Timestamp(start), "left"))
        hi = (
            self.n_days if end is None else int(self.dates.searchsorted(pd.Timestamp(end), "right"))
        )
        lo = max(lo, HISTORY_DAYS)
        if hi - lo < 1:
            raise ValueError(f"no data between {start} and {end}")
        return lo, hi


def observation(data: PriceData, day: int, hour: int, soc_frac: float) -> np.ndarray:
    """Observation for delivery hour ``hour`` of day ``day``.

    Two 24-value blocks follow the scalars: the price forecast for the day and
    yesterday's actual prices. Both are rotated so that position 0 is always
    "this hour", giving the network the same layout whatever the time of day
    (positions past midnight reuse the same day as a stand-in for tomorrow).
    """
    angle = 2 * np.pi * hour / 24
    scalars = np.array(
        [
            soc_frac,
            np.sin(angle),
            np.cos(angle),
            float(data.weekend[day]),
            float(data.weekend_next[day]),
            float(data.weekend[day - 1]),
            data.mu[day] / 100.0,
            data.sd[day] / 100.0,
        ]
    )
    return np.concatenate(
        [scalars, np.roll(data.z_forecast[day], -hour), np.roll(data.z_prev[day], -hour)]
    ).astype(np.float32)
