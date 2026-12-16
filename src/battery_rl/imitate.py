"""Imitation learning: copy what the perfect-foresight optimiser did in the past.

On historical data the optimal schedule is known after the fact. This trains
the same network as the DQN agent, but as a classifier that predicts the
optimiser's action from the agent's (lookahead-free) observation. It is a
useful yardstick for the RL agent: both see identical inputs, so any gap
between them is about the learning method, not the information.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .baselines import perfect_foresight
from .config import Config
from .dqn import DQNAgent
from .env import ACTIONS
from .features import OBS_DIM, PriceData, observation
from .train import run_agent


def oracle_dataset(
    cfg: Config, data: PriceData, day_range: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Observations along the optimal trajectory, labelled with the optimal action."""
    p = cfg.battery
    oracle = perfect_foresight(data, p, day_range)
    soc_before = np.concatenate([[p.soc_init_mwh], oracle.soc[:-1]])
    obs = np.stack(
        [
            observation(data, day_range[0] + k // 24, k % 24, soc_before[k] / p.capacity_mwh)
            for k in range(len(soc_before))
        ]
    )
    net = oracle.bought - oracle.sold  # > 0 charging, < 0 discharging
    half = 0.5 * p.max_energy_per_step
    labels = np.where(net > half, 2, np.where(net < -half, 0, 1))  # indices into ACTIONS
    return obs, labels


def train_imitation(
    cfg: Config,
    data: PriceData,
    train_range: tuple[int, int],
    val_range: tuple[int, int],
    seed: int,
    out_dir: str | Path,
    epochs: int = 20,
    verbose: bool = True,
) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs, labels = oracle_dataset(cfg, data, train_range)
    agent = DQNAgent(OBS_DIM, len(ACTIONS), cfg.dqn.hidden, seed=seed)
    optimizer = torch.optim.Adam(agent.q.parameters(), lr=1e-3)
    x, y = torch.from_numpy(obs), torch.from_numpy(labels)
    generator = torch.Generator().manual_seed(seed)

    history, best = [], -np.inf
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(order), 256):
            idx = order[start : start + 256]
            loss = nn.functional.cross_entropy(agent.q(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_profit = float(
            run_agent(agent, data, cfg.battery, val_range).hourly_profit(cfg.battery).sum()
        )
        history.append({"step": epoch, "val_profit_eur": val_profit})
        if val_profit > best:
            best = val_profit
            agent.save(out_dir / "best.pt")
        if verbose:
            print(f"  seed {seed} epoch {epoch:>2} val {val_profit:>10,.0f} EUR")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history
