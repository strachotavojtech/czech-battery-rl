# Battery trading on the Czech day-ahead power market with reinforcement learning

[![CI](https://github.com/strachotavojtech/czech-battery-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/strachotavojtech/czech-battery-rl/actions/workflows/ci.yml)

A grid battery earns money by buying electricity when it is cheap and selling it
when it is expensive. This project trains a reinforcement-learning agent to do
that on real Czech day-ahead prices and measures it against the mathematically best possible result. For any past
period, a linear programme gives the profit a trader with perfect foresight
would have made. Every strategy here is reported as a share of that optimum.

The question the project answers: *how much of the achievable profit can a
strategy capture when it has to commit before prices are known, and does
learning a policy beat the standard forecast-then-optimise approach?*

## Results

<!-- RESULTS:START -->
<!-- TABLE:START -->
Test period: 2025-01-01 to 2026-11-19. Czech (CZ) day-ahead prices.

| Strategy | Profit (EUR) | EUR per MW-year | % of optimum | Cycles/day |
|---|---:|---:|---:|---:|
| Perfect foresight (upper bound) | 161,249 | 85,605 | 100.0 | 1.50 |
| Ridge forecast + optimiser | 138,241 | 73,390 | 85.7 | 1.53 |
| Naive forecast + optimiser | 127,603 | 67,743 | 79.1 | 1.55 |
| Fixed clock rule | 32,785 | 17,405 | 20.3 | 0.93 |
| DQN agent (mean of 3 seeds) | 114,756 | 60,922 | 71.2 ± 1.7 | 1.33 |
| Imitation agent (mean of 3 seeds) | 127,813 | 67,854 | 79.3 ± 0.1 | 1.31 |
<!-- TABLE:END -->

![Cumulative profit of each strategy over the test period](results/cumulative_profit.png)

### Findings

- The best realistic strategy, a ridge-regression price forecast followed by
  the optimiser, captures 85.7 % of the hindsight optimum. The remaining gap,
  about 12,000 EUR per MW per year, is the most that a better price forecast
  could add.
- The DQN agent captures 71 %, less than the naive forecast with the optimiser.
  The spread across seeds is small (± 1.7 percentage points), so the gap is not
  explained by the random seed.
- The imitation agent has the same inputs as the DQN agent but a different
  training method, and reaches 79 %. With the same information, the DQN
  agent's training therefore costs at least 8 of the 14 points it loses to the
  optimiser.
- A fixed schedule based on the cheapest and most expensive hours of 2019–2023
  earns only 20 % of the optimum in 2025–26, because growing solar output has
  moved the cheap hours.

![Prices and stored energy in one test week](results/week.png)

![DQN validation profit during training](results/training.png)
<!-- RESULTS:END -->

## The setup

| | |
|---|---|
| Market | Czech bidding zone day-ahead auction (operated by OTE), hourly prices in EUR/MWh |
| Asset | 1 MW / 2 MWh battery, 86.5 % round-trip efficiency, 5 EUR/MWh wear cost |
| Decision | each delivery hour: charge, hold, or discharge at full power |
| Information | only prices published before the auction for that day closes |
| Train / validate / test | to end 2023 / 2024 / 2025 onwards, strictly in time order |

![Monthly average Czech day-ahead price and daily spread, 2019 to 2026](results/prices.png)

Prices rose sharply in 2022, then mostly stayed between 60 and 140 EUR/MWh
from 2023 to mid-2026. Since August 2026 they have risen again, to an average of
about 260 EUR/MWh in November 2026 (the data ends on 19 November). The daily
spread (the average of the two most expensive hours of a day minus the average
of the two cheapest) is what a battery earns from. It has stayed well above its
pre-2021 level and is largest in the summer months, when solar output is highest.

### No look-ahead

The auction for day D closes around noon on D-1, so a real trader fixes the
schedule for D knowing prices only up to the end of D-1. The agent's inputs
obey that rule and `tests/test_no_lookahead.py` enforces it: it replaces day D
and everything after it with random values and checks the agent's inputs for day D do
not change.

### Strategies compared

| Strategy | What it knows | Purpose |
|---|---|---|
| Perfect foresight (LP) | all future prices | upper bound, the 100 % mark |
| Ridge forecast + optimiser | past prices | the standard industry approach |
| Naive forecast + optimiser | past prices | how much the forecast quality matters |
| Fixed clock rule | average daily profile | a fixed daily schedule without a forecast |
| DQN agent | past prices + the same ridge forecast | reinforcement learning, trained on profit |
| Imitation agent | same inputs as DQN | same network, trained to copy the optimum in hindsight |

The DQN agent and the optimiser are given the same forecast. The optimiser
treats it as correct; the agent can learn how much weight to give it.

## Run it

```bash
git clone https://github.com/strachotavojtech/czech-battery-rl && cd czech-battery-rl
pip install -e ".[dev]"

make smoke      # whole pipeline on synthetic prices, no download (about 15 minutes on CPU)
make all        # real data: download, train 3 seeds, evaluate
make test       # 41 tests
```

On Windows, `make` is usually missing. Run the steps directly; the `python -m` form
also works where security settings block the `battery-rl` launcher:

```powershell
python -m battery_rl download
python -m battery_rl train
python -m battery_rl imitate
python -m battery_rl evaluate
```

Real prices are downloaded from the [Energy-Charts API](https://api.energy-charts.info)
(Fraunhofer ISE), which publishes the Czech prices under CC BY 4.0 from
Bundesnetzagentur | SMARD.de. They are stored locally and not committed, to keep
the repository small.

## Repository map

```
src/battery_rl/
  battery.py     physics and settlement, shared by everything
  data.py        download, cleaning (DST, 15-minute products), synthetic stand-in
  forecast.py    naive and ridge day-ahead price forecasts
  features.py    the agent's observation: what it may know, and nothing else
  baselines.py   perfect-foresight LP, forecast-then-optimise, clock rule
  env.py         Gymnasium environment with reward shaping
  dqn.py         Double DQN written out in full (about 130 lines)
  imitate.py     imitation of the hindsight optimum
  train.py       training loop with model selection on the validation year
  evaluate.py    out-of-sample comparison      plots.py   figures
configs/default.yaml   every experiment setting
docs/WALKTHROUGH.md    design decisions and the reasoning behind each
```

## Limitations

- Only the day-ahead market is modelled. Real Czech batteries earn much of
  their revenue from balancing services and intraday trading.
- The battery is assumed not to affect prices. That holds for 1 MW, not for a
  battery of 100 MW.
- Prices are hourly. Since October 2025 the market trades 15-minute products,
  which are averaged to hourly here; this understates the available spread.
- Grid fees, taxes and imbalance costs are not included, and battery wear is a
  simple linear cost per MWh.
- Each agent is trained with only three random seeds.

Possible extensions are listed in `docs/WALKTHROUGH.md`.

## Licence

Code: MIT. Price data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
Bundesnetzagentur | SMARD.de, retrieved through Energy-Charts (Fraunhofer ISE).
The tables and figures in `results/` are derived from that data.

## Use of AI

This project was built with the assistance of Claude, using it for coding, text polish as well as research in the field.