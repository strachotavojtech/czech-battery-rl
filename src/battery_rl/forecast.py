"""Day-ahead price forecasts that use only days before the one being forecast.

They work on any object exposing ``prices`` (days x 24), ``dates``, and the
trailing-week statistics ``mu`` and ``sd`` — in practice a ``PriceData``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

HISTORY_DAYS = 7  # every feature and forecast needs this many earlier days

Forecaster = Callable[[Any, int], np.ndarray]


def naive_forecast(data: Any, day: int) -> np.ndarray:
    """Standard naive forecast: yesterday for Tue-Fri, same weekday last week otherwise."""
    weekday = data.dates[day].dayofweek
    return data.prices[day - 1] if 1 <= weekday <= 4 else data.prices[day - 7]


class RidgeForecaster:
    """Linear day-ahead forecast of all 24 hours, refitted as time passes.

    Inputs are the prices of days D-1, D-2 and D-7 (z-scored against the
    trailing week) plus weekday dummies. It is retrained every ``refit_every``
    days on the most recent ``window`` days, always using only days before D.
    """

    def __init__(self, alpha: float = 10.0, window: int = 730, refit_every: int = 30):
        self.alpha, self.window, self.refit_every = alpha, window, refit_every
        self._weights: np.ndarray | None = None
        self._fitted_at = -(10**9)

    @staticmethod
    def _features(data: Any, day: int) -> np.ndarray:
        mu, sd = data.mu[day], data.sd[day]
        lags = [(data.prices[day - k] - mu) / sd for k in (1, 2, 7)]
        weekday = np.zeros(7)
        weekday[data.dates[day].dayofweek] = 1.0
        return np.concatenate([*lags, weekday])

    def _fit(self, data: Any, day: int) -> None:
        first = max(2 * HISTORY_DAYS, day - self.window)
        days = range(first, day)
        x = np.stack([self._features(data, i) for i in days])
        y = np.stack([(data.prices[i] - data.mu[i]) / data.sd[i] for i in days])
        gram = x.T @ x + self.alpha * np.eye(x.shape[1])
        self._weights = np.linalg.solve(gram, x.T @ y)
        self._fitted_at = day

    def __call__(self, data: Any, day: int) -> np.ndarray:
        if day - 2 * HISTORY_DAYS < 30:
            return naive_forecast(data, day)
        if self._weights is None or not 0 <= day - self._fitted_at < self.refit_every:
            self._fit(data, day)
        z = self._features(data, day) @ self._weights
        return data.mu[day] + data.sd[day] * z
