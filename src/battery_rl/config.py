"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .battery import BatteryParams


@dataclass(frozen=True)
class DataConfig:
    path: str = "data/cz_day_ahead.csv"
    bidding_zone: str = "CZ"
    start: str = "2019-01-01"
    timezone: str = "Europe/Prague"


@dataclass(frozen=True)
class SplitConfig:
    train_end: str = "2023-12-31"
    val_end: str = "2024-12-31"


@dataclass(frozen=True)
class EnvConfig:
    episode_days: int = 7
    gamma: float = 0.998
    shaping: bool = True


@dataclass(frozen=True)
class DQNConfig:
    total_steps: int = 200_000
    hidden: tuple[int, ...] = (256, 256)
    lr: float = 1e-4
    batch_size: int = 128
    buffer_size: int = 200_000
    warmup_steps: int = 2_000
    tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.4
    eval_every: int = 20_000
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    battery: BatteryParams = field(default_factory=BatteryParams)
    env: EnvConfig = field(default_factory=EnvConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)


def _build(cls, values: dict | None):
    values = dict(values or {})
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} settings: {sorted(unknown)}")
    for key, value in values.items():
        if isinstance(value, list):
            values[key] = tuple(value)
    return cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sections = {f.name: f.default_factory for f in fields(Config)}
    unknown = set(raw) - set(sections)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return Config(**{name: _build(cls, raw.get(name)) for name, cls in sections.items()})
