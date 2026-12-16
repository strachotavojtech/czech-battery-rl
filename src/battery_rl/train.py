"""Training loop with model selection on the validation year."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import Trajectory
from .battery import BatteryParams
from .config import Config
from .dqn import DQNAgent, ReplayBuffer
from .env import ACTIONS, BatteryEnv
from .features import OBS_DIM, PriceData


def run_agent(
    agent: DQNAgent,
    data: PriceData,
    battery: BatteryParams,
    day_range: tuple[int, int],
    name: str = "DQN agent",
) -> Trajectory:
    """Run the greedy policy once through ``day_range`` and record what it did."""
    env = BatteryEnv(data, battery, day_range, random_start=False, shaping=False)
    obs, _ = env.reset()
    bought, sold, soc = [], [], []
    done = False
    while not done:
        obs, _, _, done, info = env.step(agent.act(obs))
        bought.append(info["bought_mwh"])
        sold.append(info["sold_mwh"])
        soc.append(info["soc_mwh"])
    lo, hi = day_range
    return Trajectory(
        name, np.array(bought), np.array(sold), np.array(soc), data.prices[lo:hi].ravel()
    )


def train_one_seed(
    cfg: Config,
    data: PriceData,
    train_range: tuple[int, int],
    val_range: tuple[int, int],
    seed: int,
    out_dir: str | Path,
    verbose: bool = True,
) -> list[dict]:
    """Train one agent; keep the checkpoint with the best validation profit.

    Selecting on the validation year (never the test period) is what makes the
    final test numbers an honest out-of-sample estimate.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cfg.dqn
    env = BatteryEnv(
        data, cfg.battery, train_range, cfg.env.episode_days, True, cfg.env.gamma, cfg.env.shaping
    )
    agent = DQNAgent(OBS_DIM, len(ACTIONS), c.hidden, c.lr, cfg.env.gamma, c.tau, seed)
    buffer = ReplayBuffer(c.buffer_size, OBS_DIM, seed)

    history: list[dict] = []
    best = -np.inf
    losses: list[float] = []
    obs, _ = env.reset(seed=seed)
    decay_steps = max(1, int(c.eps_decay_frac * c.total_steps))

    for step in range(1, c.total_steps + 1):
        epsilon = max(c.eps_end, c.eps_start - (c.eps_start - c.eps_end) * step / decay_steps)
        action = agent.act(obs, epsilon)
        next_obs, reward, _, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs)
        obs = env.reset()[0] if truncated else next_obs

        if step > c.warmup_steps:
            losses.append(agent.update(buffer.sample(c.batch_size)))

        if step % c.eval_every == 0 or step == c.total_steps:
            val_profit = float(
                run_agent(agent, data, cfg.battery, val_range).hourly_profit(cfg.battery).sum()
            )
            record = {
                "step": step,
                "epsilon": round(epsilon, 4),
                "loss": float(np.mean(losses)) if losses else None,
                "val_profit_eur": val_profit,
            }
            history.append(record)
            losses = []
            if val_profit > best:
                best = val_profit
                agent.save(out_dir / "best.pt")
            if verbose:
                print(
                    f"  seed {seed} step {step:>7,} eps {epsilon:.2f} val {val_profit:>10,.0f} EUR"
                )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history
