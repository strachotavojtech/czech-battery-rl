"""Benchmarks the agent is measured against.

* ``solve_schedule`` — a linear programme giving the profit-maximising schedule
  for a known price path. Run over the whole test period it is the
  perfect-foresight optimum: an upper bound no real strategy can beat.
* ``forecast_then_optimise`` — the industry-standard approach and the honest
  competitor: forecast tomorrow's prices, optimise against the forecast, get
  paid at the real prices. It has exactly the information the agent has.
* ``clock_rule`` — charge and discharge at fixed hours every day.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .battery import CHARGE, DISCHARGE, IDLE, BatteryParams, apply_action
from .features import PriceData
from .forecast import Forecaster


@dataclass
class Trajectory:
    """Hour-by-hour record of a strategy over an evaluation period."""

    name: str
    bought: np.ndarray  # MWh from the grid per hour
    sold: np.ndarray  # MWh to the grid per hour
    soc: np.ndarray  # MWh in the battery at the end of each hour
    prices: np.ndarray  # EUR/MWh actually paid/received

    def hourly_profit(self, p: BatteryParams) -> np.ndarray:
        market = self.prices * (self.sold - self.bought)
        return market - p.degradation_eur_per_mwh * (self.sold + self.bought)


# --------------------------------------------------------------------------- LP


def solve_schedule(
    prices: np.ndarray, p: BatteryParams, soc0_mwh: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Profit-maximising schedule for a known price path.

    Variables per step t: charge c_t, discharge d_t (grid-side MWh), state s_t.

        max  sum_t  price_t (d_t - c_t) - wear (c_t + d_t)
        s.t. s_t = s_{t-1} + eta_c c_t - d_t / eta_d        (energy balance)
             c_t + d_t <= P dt                              (one connection)
             0 <= s_t <= E,  c_t, d_t >= 0

    ``c_t + d_t <= P dt`` lets the battery split an hour between charging and
    discharging but never do both at full power, which is what keeps the bound
    physical when prices go negative.
    """
    prices = np.asarray(prices, dtype=np.float64)
    T = len(prices)
    e_max = p.max_energy_per_step
    wear = p.degradation_eur_per_mwh

    cost = np.concatenate([prices + wear, -(prices - wear), np.zeros(T)])

    eye = sparse.identity(T, format="csr")
    lag = sparse.diags([np.ones(T - 1)], [-1], shape=(T, T), format="csr")
    a_eq = sparse.hstack([-p.eta_charge * eye, eye / p.eta_discharge, eye - lag], format="csr")
    b_eq = np.zeros(T)
    b_eq[0] = soc0_mwh

    a_ub = sparse.hstack([eye, eye, sparse.csr_matrix((T, T))], format="csr")
    b_ub = np.full(T, e_max)

    bounds = [(0, e_max)] * (2 * T) + [(0, p.capacity_mwh)] * T
    result = linprog(
        cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    if not result.success:
        raise RuntimeError(f"schedule LP failed: {result.message}")
    x = np.clip(result.x, 0.0, None)
    return x[:T], x[T : 2 * T], x[2 * T :]


def perfect_foresight(data: PriceData, p: BatteryParams, day_range: tuple[int, int]) -> Trajectory:
    lo, hi = day_range
    prices = data.prices[lo:hi].ravel()
    c, d, s = solve_schedule(prices, p, p.soc_init_mwh)
    return Trajectory("Perfect foresight (upper bound)", c, d, s, prices)


# --------------------------------------------------------------------------- forecast + LP


def forecast_then_optimise(
    data: PriceData,
    p: BatteryParams,
    day_range: tuple[int, int],
    forecaster: Forecaster,
    name: str,
) -> Trajectory:
    """Each day: forecast, optimise two days ahead, execute day one at real prices.

    Planning over 48 hours (the second day reuses the forecast) stops the
    optimiser from always emptying the battery at midnight.
    """
    lo, hi = day_range
    soc = p.soc_init_mwh
    bought, sold, socs = [], [], []
    for day in range(lo, hi):
        forecast = np.asarray(forecaster(data, day), dtype=np.float64)
        c, d, s = solve_schedule(np.concatenate([forecast, forecast]), p, soc)
        bought.append(c[:24])
        sold.append(d[:24])
        socs.append(s[:24])
        soc = float(np.clip(s[23], 0.0, p.capacity_mwh))
    return Trajectory(
        name,
        np.concatenate(bought),
        np.concatenate(sold),
        np.concatenate(socs),
        data.prices[lo:hi].ravel(),
    )


# --------------------------------------------------------------------------- rules


def run_discrete_policy(
    data: PriceData,
    p: BatteryParams,
    day_range: tuple[int, int],
    policy: Callable[[int, int, float], int],
    name: str,
) -> Trajectory:
    """Roll a ``policy(day, hour, soc_mwh) -> direction`` through the period."""
    lo, hi = day_range
    n = (hi - lo) * 24
    bought, sold, socs = np.zeros(n), np.zeros(n), np.zeros(n)
    soc = p.soc_init_mwh
    for k in range(n):
        day, hour = lo + k // 24, k % 24
        soc, bought[k], sold[k] = apply_action(p, soc, policy(day, hour, soc))
        socs[k] = soc
    return Trajectory(name, bought, sold, socs, data.prices[lo:hi].ravel())


def clock_rule(
    data: PriceData,
    p: BatteryParams,
    day_range: tuple[int, int],
    fit_range: tuple[int, int],
) -> Trajectory:
    """Charge in the cheapest hours and discharge in the dearest, fixed from training data."""
    profile = data.prices[fit_range[0] : fit_range[1]].mean(axis=0)
    k = int(np.ceil(p.capacity_mwh / p.max_energy_per_step))
    order = np.argsort(profile)
    charge_hours, discharge_hours = set(order[:k].tolist()), set(order[-k:].tolist())

    def policy(_day: int, hour: int, _soc: float) -> int:
        if hour in charge_hours:
            return CHARGE
        if hour in discharge_hours:
            return DISCHARGE
        return IDLE

    return run_discrete_policy(data, p, day_range, policy, "Fixed clock rule")
