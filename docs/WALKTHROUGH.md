# Walkthrough: design decisions

This document explains the main design decisions, section by section, with the
file each one lives in. It is meant to be read alongside the code.

## 1. The upper bound (`baselines.py`)

For any past period, the highest profit the battery could have made can be
computed exactly. Once all prices are known, choosing when to charge and
discharge is a linear programme:

- variables per hour: energy charged `c`, energy discharged `d`, stored energy `s`;
- maximise `sum price * (d - c) - wear * (c + d)`;
- subject to the energy balance `s_t = s_{t-1} + eta_c * c_t - d_t / eta_d`,
  storage limits, and `c_t + d_t <= power`.

The last constraint matters when prices are negative. Without it, the solver
could charge and discharge at full power in the same hour and waste energy on
purpose, which a real battery cannot do.

`tests/test_baselines.py::test_no_strategy_beats_perfect_foresight` checks that
no other strategy earns more than this bound.

## 2. What the agent is allowed to see (`features.py`)

The day-ahead auction for day D closes at noon on D-1. Prices for D-1 were
published on D-2, so they are known; prices for D are not. Every input is built
from days before D:

- yesterday's 24 prices,
- a ridge-regression forecast of today's 24 prices (itself trained only on the past),
- hour of day, weekend flags, the battery's charge level,
- the level and volatility of prices over the last week.

Prices are given to the network relative to the previous seven days: each price
has the week's mean subtracted and is divided by the week's standard deviation
(a z-score). Prices averaged roughly 40 EUR/MWh in 2019 and several hundred in
2022, so a network fed prices in euros would have to learn each price level
separately. In relative terms, a cheap hour looks the same in both years.

The two 24-value blocks (yesterday's prices and the forecast) are rotated so
that the first position is always the current hour. The network then sees the
coming hours in the same order whatever the time of day.

## 3. The reward and the discount factor (`env.py`)

The reward is based on the hour's cash flow, with two adjustments.

Charging is an immediate cost whose payoff comes hours later, which makes it
hard to learn. The reward therefore values stored energy at a reference price
(potential-based reward shaping), so buying below that price is rewarded when
it happens. Shaping of this form does not change which policy is optimal
(Ng, Harada & Russell, 1999).
`test_shaped_rewards_add_up_to_real_profit_plus_inventory_change` checks the
bookkeeping.

Price levels differ a lot between years, so rewards are also divided by recent
price volatility. This keeps the size of the learning signal comparable across
calm and volatile periods.

RL discounts future rewards by a factor `gamma` per step. With hourly steps,
the common default `gamma = 0.99` makes revenue ten hours away worth 10 % less.
The margin on a typical overnight-to-morning trade is about that size, so the
agent skipped such trades and settled on one cycle a day. On the synthetic
test data, validation profit as a share of the optimum was:

| gamma | 0.90 | 0.95 | 0.99 | 0.996 | 0.998 |
|---|---|---|---|---|---|
| share of optimum | about 20 % | about 40 % | about 60 % | about 65 % | about 69 % |

The goal is undiscounted profit, so `gamma` should be as close to 1 as training
stability allows. It is set to 0.998, with a lower learning rate. The 0.998 run
also used that lower learning rate and trained longer, so the last column is
not a clean one-variable comparison. Each figure comes from a single seed and
from synthetic data, so the table shows the direction of the effect, not its
size on real prices.

## 4. Episode boundaries (`dqn.py`, `env.py`)

A training episode is a random week. When the week ends, the market does not;
the episode is only cut off. Treating that point as a terminal state would
teach the agent that energy left in the battery at the end of the week is
worthless. The environment therefore reports `truncated`, never `terminated`,
and the replay buffer has no "done" flag: every update uses the value of the
next state.

## 5. The agent (`dqn.py`)

The agent is a Double DQN with a replay buffer and a slowly updated target
network. It is written out in full rather than imported from a library, so each
part can be read directly.

The replay buffer stores past transitions and trains on random samples of them,
because consecutive hours are strongly correlated. The target network provides
the values the network is trained towards; without it, those values would
change with every update. Double DQN uses one network to choose the next action
and the other to value it, which reduces the overestimation that comes from
taking the maximum of noisy estimates. Huber loss and gradient clipping limit
the effect of the occasional very large error caused by price spikes.

The actions are charge, hold or discharge, always at full power. The optimal
schedule uses full power in most hours, so this costs little and keeps the
action space small.

## 6. Evaluation (`train.py`, `evaluate.py`)

- The data is split strictly by time: training up to the end of 2023,
  validation on 2024, testing from 2025.
- The checkpoint used for testing is chosen on the validation year. The test
  period is used once, at the end.
- Each agent is trained with three random seeds, and results report the mean
  and the spread across them.
- Training episodes start with a random charge level, so the agent also learns
  from states its own policy would rarely reach.

## 7. The baselines (`baselines.py`, `forecast.py`, `imitate.py`)

Forecast then optimise is the standard approach in practice: forecast
tomorrow's prices, then compute the best schedule for that forecast. For a
battery, only the ranking of hours within a day matters, and even a simple
forecast usually gets the daily shape roughly right, which makes this a strong
baseline.

The imitation agent uses the same network and the same inputs as the DQN agent,
but is trained to copy the hindsight-optimal actions instead of learning from
rewards. Comparing the two separates two questions: whether the inputs contain
enough information to trade well (imitation), and whether reinforcement
learning manages to use it (DQN).

## 8. Data handling (`data.py`)

- Daylight-saving days have 23 or 25 hours. They are normalised to 24: the
  repeated hour is averaged and the missing hour is interpolated, as is common
  in the price-forecasting literature.
- Gaps of up to 3 hours are interpolated; every hour of a longer gap takes the
  price from 24 hours earlier.
- From October 2025 the auction clears 15-minute products. These are averaged
  to hourly, which understates what a battery could earn.
- The synthetic price generator exists so that the tests and CI run without
  downloading data. No reported result uses it.

## 9. Possible extensions in the future

1. Trade the 15-minute products directly.
2. Add the intraday market as a second stage after the day-ahead commitment.
3. Continuous actions (SAC or PPO) and a degradation model that depends on
   depth of discharge.
4. Wind and solar generation forecasts (Czech
   and German), German prices, gas prices.
5. A small dashboard showing the next day's schedule after each auction.
6. Model the DQN on more seeds
