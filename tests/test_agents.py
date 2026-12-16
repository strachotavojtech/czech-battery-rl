from dataclasses import replace

import numpy as np
import pytest
import torch

from battery_rl.config import Config, DQNConfig, load_config
from battery_rl.dqn import DQNAgent, ReplayBuffer
from battery_rl.env import ACTIONS
from battery_rl.evaluate import update_readme
from battery_rl.features import OBS_DIM
from battery_rl.imitate import oracle_dataset, train_imitation
from battery_rl.train import run_agent, train_one_seed

TINY = DQNConfig(total_steps=600, warmup_steps=100, eval_every=300, hidden=(32,), seeds=(0,))


def test_replay_buffer_overwrites_oldest():
    buffer = ReplayBuffer(3, 2)
    for i in range(5):
        buffer.add(np.full(2, i), i % 3, float(i), np.full(2, i + 1))
    assert buffer.size == 3 and set(buffer.reward.tolist()) == {2.0, 3.0, 4.0}
    obs, action, reward, next_obs = buffer.sample(8)
    assert obs.shape == (8, 2) and action.dtype == torch.int64


def test_update_moves_q_values_towards_the_reward():
    """One state, discount 0: Q(action) must converge to that action's reward."""
    agent = DQNAgent(4, 3, hidden=(16,), lr=1e-2, gamma=0.0, seed=0)
    obs = torch.ones(64, 4)
    rewards = torch.tensor([1.0, -1.0, 0.5])
    for _ in range(400):
        action = torch.randint(0, 3, (64,))
        agent.update((obs, action, rewards[action], obs))
    q = agent.q(torch.ones(1, 4)).squeeze(0)
    assert torch.allclose(q, rewards, atol=0.1)


def test_checkpoint_round_trip_preserves_the_policy(tmp_path):
    agent = DQNAgent(OBS_DIM, len(ACTIONS), hidden=(32,), seed=1)
    agent.save(tmp_path / "a.pt")
    clone = DQNAgent.load(tmp_path / "a.pt")
    obs = np.random.default_rng(0).normal(size=(20, OBS_DIM)).astype(np.float32)
    assert [agent.act(o) for o in obs] == [clone.act(o) for o in obs]


def test_training_runs_end_to_end_and_saves_the_best_checkpoint(data, tmp_path):
    cfg = replace(Config(), dqn=TINY)
    history = train_one_seed(cfg, data, (7, 90), (90, 110), 0, tmp_path, verbose=False)
    assert len(history) == 2 and (tmp_path / "best.pt").exists()
    trajectory = run_agent(DQNAgent.load(tmp_path / "best.pt"), data, cfg.battery, (90, 110))
    assert len(trajectory.soc) == 20 * 24
    assert trajectory.soc.max() <= cfg.battery.capacity_mwh + 1e-9


def test_training_is_reproducible_for_a_fixed_seed(data, tmp_path):
    cfg = replace(Config(), dqn=TINY)
    a = train_one_seed(cfg, data, (7, 90), (90, 110), 0, tmp_path / "a", verbose=False)
    b = train_one_seed(cfg, data, (7, 90), (90, 110), 0, tmp_path / "b", verbose=False)
    assert [h["val_profit_eur"] for h in a] == pytest.approx([h["val_profit_eur"] for h in b])


def test_imitation_labels_and_training(data, tmp_path):
    cfg = replace(Config(), dqn=TINY)
    obs, labels = oracle_dataset(cfg, data, (7, 90))
    assert obs.shape == (83 * 24, OBS_DIM) and set(np.unique(labels)) <= {0, 1, 2}
    history = train_imitation(cfg, data, (7, 90), (90, 110), 0, tmp_path, epochs=2, verbose=False)
    assert len(history) == 2 and (tmp_path / "best.pt").exists()


def test_config_file_loads_and_rejects_typos(tmp_path):
    assert load_config("configs/default.yaml").battery.capacity_mwh == 2.0
    bad = tmp_path / "bad.yaml"
    bad.write_text("battery:\n  capacty_mwh: 3\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_readme_table_is_replaced_only_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- TABLE:START -->\nold\n<!-- TABLE:END -->\noutro\n")
    assert update_readme(readme, "| new |")
    assert readme.read_text() == "intro\n<!-- TABLE:START -->\n| new |\n<!-- TABLE:END -->\noutro\n"
    unmarked = tmp_path / "OTHER.md"
    unmarked.write_text("no markers")
    assert not update_readme(unmarked, "x") and unmarked.read_text() == "no markers"
    assert not update_readme(tmp_path / "missing.md", "x")


def test_readme_update_keeps_windows_line_endings(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_bytes(b"a\r\n<!-- TABLE:START -->\r\nold\r\n<!-- TABLE:END -->\r\nb\r\n")
    assert update_readme(readme, "| x |\n| y |")
    raw = readme.read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") and b"| x |\r\n| y |" in raw
