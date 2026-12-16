"""Gymnasium environment: one step is one delivery hour.

The agent picks discharge / idle / charge at full power. Its observation only
contains information available before the day-ahead auction for that day (see
``features.py``), so a trained policy is a schedule that could really have been
submitted.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .battery import BatteryParams, apply_action, profit
from .features import OBS_DIM, PriceData, observation

ACTIONS = (-1, 0, 1)  # discharge, idle, charge


class BatteryEnv(gym.Env):
    """Battery trading against historical day-ahead prices.

    Training mode (``random_start=True``) samples a random week and a random
    starting charge each episode. Evaluation mode runs once through the whole
    ``day_range`` from the configured starting charge.

    Reward. The raw cash flow is hard to learn from: charging is an immediate
    loss whose payoff arrives hours later. Two adjustments are made:

    * potential-based shaping (Ng, Harada & Russell 1999) — stored energy is
      marked to market at a reference price fixed for the episode, so buying
      cheap is rewarded when it happens. This provably leaves the optimal
      policy of the discounted problem unchanged;
    * the reward is divided by the recent price volatility, so a calm 2019 week
      and a 2022 crisis week produce learning signals of similar size.

    Discounting itself is the subtle part. What we care about is undiscounted
    profit, and a discount factor of 0.99 per hour makes energy held for ten
    hours look 10 % less valuable, which is as large as the margin on many
    trades. ``gamma`` therefore defaults to 0.998 (see docs/WALKTHROUGH.md).

    The real EUR cash flow is always reported in ``info["profit_eur"]`` and is
    what every evaluation uses.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: PriceData,
        battery: BatteryParams,
        day_range: tuple[int, int],
        episode_days: int = 7,
        random_start: bool = True,
        gamma: float = 0.99,
        shaping: bool = True,
    ):
        self.data, self.battery = data, battery
        self.lo, self.hi = day_range
        self.random_start = random_start
        self.episode_days = episode_days if random_start else self.hi - self.lo
        if self.hi - self.lo < self.episode_days:
            raise ValueError("day_range is shorter than one episode")
        self.gamma, self.shaping = gamma, shaping

        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self._day0 = self.lo
        self._t = 0
        self._soc = 0.0
        self._ref_price = 0.0
        self._scale = 1.0

    # -- helpers

    def _obs(self) -> np.ndarray:
        day = min(self._day0 + self._t // 24, self.hi - 1)
        return observation(self.data, day, self._t % 24, self._soc / self.battery.capacity_mwh)

    def _potential(self, soc_mwh: float) -> float:
        return soc_mwh * self.battery.eta_discharge * self._ref_price

    # -- gym API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.random_start:
            self._day0 = int(self.np_random.integers(self.lo, self.hi - self.episode_days + 1))
            self._soc = float(self.np_random.uniform(0.0, self.battery.capacity_mwh))
        else:
            self._day0 = self.lo
            self._soc = self.battery.soc_init_mwh
        self._t = 0
        self._ref_price = float(self.data.mu[self._day0])
        self._scale = float(self.data.sd[self._day0]) * self.battery.max_energy_per_step
        return self._obs(), {}

    def step(self, action: int):
        day, hour = self._day0 + self._t // 24, self._t % 24
        price = float(self.data.prices[day, hour])
        old_soc = self._soc
        self._soc, bought, sold = apply_action(self.battery, old_soc, ACTIONS[int(action)])
        cash = profit(self.battery, price, bought, sold)

        reward = cash
        if self.shaping:
            reward += self.gamma * self._potential(self._soc) - self._potential(old_soc)
        reward /= self._scale

        self._t += 1
        truncated = self._t >= self.episode_days * 24
        info = {
            "profit_eur": cash,
            "price": price,
            "bought_mwh": bought,
            "sold_mwh": sold,
            "soc_mwh": self._soc,
        }
        # Never "terminated": the market does not end, the episode is just cut,
        # so the learner must keep bootstrapping from the last state.
        return self._obs(), float(reward), False, truncated, info
