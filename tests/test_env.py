import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from battery_rl.env import BatteryEnv
from battery_rl.features import OBS_DIM


def test_env_follows_the_gymnasium_api(data, battery):
    check_env(BatteryEnv(data, battery, data.day_range(None, None)), skip_render_check=True)


def test_training_episode_is_one_week(data, battery):
    env = BatteryEnv(data, battery, data.day_range(None, None), episode_days=7)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    steps, truncated, terminated = 0, False, False
    while not truncated:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == 7 * 24 and terminated is False


def test_evaluation_episode_covers_the_whole_range_from_configured_charge(data, battery):
    days = (30, 45)
    env = BatteryEnv(data, battery, days, random_start=False)
    env.reset()
    profits, truncated = [], False
    while not truncated:
        _, _, _, truncated, info = env.step(1)  # idle
        profits.append(info["profit_eur"])
    assert len(profits) == 15 * 24 and sum(profits) == 0


def test_shaped_rewards_add_up_to_real_profit_plus_inventory_change(data, battery):
    """With gamma = 1 the shaping terms telescope, so shaping cannot invent profit."""
    env = BatteryEnv(data, battery, data.day_range(None, None), gamma=1.0)
    env.reset(seed=3)
    start_value = env._potential(env._soc)
    rng = np.random.default_rng(0)
    shaped, cash, truncated = 0.0, 0.0, False
    while not truncated:
        _, reward, _, truncated, info = env.step(int(rng.integers(3)))
        shaped += reward * env._scale
        cash += info["profit_eur"]
    assert shaped == pytest.approx(cash + env._potential(env._soc) - start_value, rel=1e-6)


def test_same_seed_gives_same_episode(data, battery):
    days = data.day_range(None, None)
    a, _ = BatteryEnv(data, battery, days).reset(seed=11)
    b, _ = BatteryEnv(data, battery, days).reset(seed=11)
    np.testing.assert_array_equal(a, b)
