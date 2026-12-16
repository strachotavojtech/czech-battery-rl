"""Double DQN, written out in full so every line can be explained.

Ingredients, all standard:

* a Q-network mapping an observation to one value per action;
* a replay buffer, so updates use decorrelated past experience;
* a slowly-tracking target network, for stable bootstrap targets;
* Double DQN (van Hasselt et al. 2016): the online network chooses the next
  action, the target network values it, which curbs over-optimistic estimates;
* Huber loss and gradient clipping, because electricity prices spike.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: tuple[int, ...] = (256, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        width = obs_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    """Fixed-size ring buffer of (obs, action, reward, next_obs) transitions.

    There is no "done" flag: episodes in this problem are only ever cut short,
    never truly finished, so every transition bootstraps from its next state.
    """

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.capacity, self.size, self._pos = capacity, 0, 0
        self._rng = np.random.default_rng(seed)

    def add(self, obs, action: int, reward: float, next_obs) -> None:
        i = self._pos
        self.obs[i], self.action[i], self.reward[i], self.next_obs[i] = (
            obs,
            action,
            reward,
            next_obs,
        )
        self._pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = self._rng.integers(0, self.size, batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.action[idx]),
            torch.from_numpy(self.reward[idx]),
            torch.from_numpy(self.next_obs[idx]),
        )


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: tuple[int, ...] = (256, 256),
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        seed: int = 0,
    ):
        torch.manual_seed(seed)
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, tuple(hidden)
        self.gamma, self.tau = gamma, tau
        self.q = QNetwork(obs_dim, n_actions, self.hidden)
        self.q_target = QNetwork(obs_dim, n_actions, self.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self._rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        """Epsilon-greedy action; ``epsilon=0`` is the deployed (greedy) policy."""
        if epsilon > 0 and self._rng.random() < epsilon:
            return int(self._rng.integers(self.n_actions))
        return int(self.q(torch.from_numpy(obs).unsqueeze(0)).argmax(dim=1).item())

    def update(self, batch: tuple[torch.Tensor, ...]) -> float:
        obs, action, reward, next_obs = batch
        with torch.no_grad():
            best_next = self.q(next_obs).argmax(dim=1, keepdim=True)
            next_value = self.q_target(next_obs).gather(1, best_next).squeeze(1)
            target = reward + self.gamma * next_value
        predicted = self.q(obs).gather(1, action.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(predicted, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()

        with torch.no_grad():  # target network drifts slowly towards the online one
            for w_target, w in zip(self.q_target.parameters(), self.q.parameters(), strict=True):
                w_target.mul_(1 - self.tau).add_(self.tau * w)
        return float(loss.item())

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.q.state_dict(),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "hidden": list(self.hidden),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> DQNAgent:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(blob["obs_dim"], blob["n_actions"], tuple(blob["hidden"]))
        agent.q.load_state_dict(blob["state_dict"])
        agent.q_target.load_state_dict(blob["state_dict"])
        return agent
