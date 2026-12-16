"""Figures for the README. Colour follows the strategy, never its rank."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baselines import Trajectory
from .battery import BatteryParams
from .evaluate import CLOCK, DQN, IMITATION, NAIVE_LP, ORACLE, RIDGE_LP

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLOURS = {
    ORACLE: "#52514e",
    DQN: "#2a78d6",
    RIDGE_LP: "#eb6834",
    IMITATION: "#1baf7a",
    NAIVE_LP: "#eda100",
    CLOCK: "#e87ba4",
}
SHORT = {ORACLE: "Perfect foresight"}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge end-of-line labels apart so they never overlap."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)
    for a, b in zip(order[:-1], order[1:], strict=True):
        if placed[b] - placed[a] < min_gap:
            placed[b] = placed[a] + min_gap
    return placed.tolist()


def cumulative_profit(
    trajectories: list[Trajectory], p: BatteryParams, start: pd.Timestamp, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=SURFACE)
    _style(ax)
    ends, lines = [], []
    for t in trajectories:
        daily = t.hourly_profit(p).reshape(-1, 24).sum(axis=1).cumsum() / 1000
        days = pd.date_range(start, periods=len(daily), freq="D")
        colour = COLOURS.get(t.name, MUTED)
        ax.plot(days, daily, color=colour, linewidth=2, linestyle="--" if t.name == ORACLE else "-")
        ends.append(float(daily[-1]))
        lines.append((t.name, colour, days[-1]))
    span = max(ends) - min(min(ends), 0)
    width = days[-1] - days[0]
    label_x = days[-1] + width * 0.05
    for (name, colour, x), y_line, y_text in zip(
        lines, ends, _spread_labels(ends, 0.05 * span), strict=True
    ):
        # a leader in the series colour ties each label to its own line end
        ax.plot([x, label_x], [y_line, y_text], color=colour, linewidth=1, clip_on=False)
        ax.plot([x], [y_line], "o", color=colour, markersize=5)
        ax.annotate(
            f"{SHORT.get(name, name)}  {y_line:,.0f}k",
            (label_x, y_text),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlim(days[0], days[-1] + width * 0.42)
    ax.set_xticks([t for t in ax.get_xticks() if t <= matplotlib.dates.date2num(days[-1])])
    ax.set_ylabel("Cumulative profit (thousand EUR)", color=MUTED, fontsize=10)
    ax.set_title(
        "Out-of-sample profit of each strategy", loc="left", color=INK, fontsize=13, weight="bold"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def example_week(
    trajectories: list[Trajectory],
    p: BatteryParams,
    start: pd.Timestamp,
    week_start_day: int,
    path: Path,
) -> None:
    """Prices on top, battery charge below — two panels rather than two y-axes."""
    chosen = [t for t in trajectories if t.name in (ORACLE, DQN, RIDGE_LP)]
    lo, hi = week_start_day * 24, (week_start_day + 7) * 24
    hours = pd.date_range(start + pd.Timedelta(days=week_start_day), periods=hi - lo, freq="h")
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, facecolor=SURFACE, height_ratios=[1, 1.2]
    )
    _style(top)
    _style(bottom)
    top.step(hours, chosen[0].prices[lo:hi], where="post", color=INK, linewidth=1.5)
    top.set_ylabel("Day-ahead price (EUR/MWh)", color=MUTED, fontsize=10)
    top.set_title(
        "One test week: prices and what each strategy stored",
        loc="left",
        color=INK,
        fontsize=13,
        weight="bold",
    )
    for t in chosen:
        bottom.plot(
            hours,
            t.soc[lo:hi],
            color=COLOURS[t.name],
            linewidth=2,
            linestyle="--" if t.name == ORACLE else "-",
            label=SHORT.get(t.name, t.name),
        )
    bottom.set_ylabel("Energy in battery (MWh)", color=MUTED, fontsize=10)
    bottom.set_ylim(-0.05 * p.capacity_mwh, 1.3 * p.capacity_mwh)
    bottom.legend(loc="upper left", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def training_curves(histories: dict[int, list[dict]], optimum_val_eur: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
    _style(ax)
    for seed, history in sorted(histories.items()):
        steps = [h["step"] / 1000 for h in history]
        share = [100 * h["val_profit_eur"] / optimum_val_eur for h in history]
        ax.plot(steps, share, color=COLOURS[DQN], linewidth=2, alpha=0.85)
        ax.annotate(
            f"seed {seed}", (steps[-1], share[-1]), xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=8, color=MUTED,
        )  # fmt: skip
    ax.set_xlabel("Training steps (thousand)", color=MUTED, fontsize=10)
    ax.set_ylabel("Validation profit, % of optimum", color=MUTED, fontsize=10)
    ax.set_title(
        "DQN agent learning progress on the validation year",
        loc="left",
        color=INK,
        fontsize=13,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def price_history(
    data,
    battery_hours: int,
    periods: dict[str, tuple[int, int]],
    path: Path,
) -> None:
    """Monthly average price and average daily spread, with the data split shaded.

    The spread is the mean of the ``battery_hours`` dearest hours of each day
    minus the mean of its ``battery_hours`` cheapest hours: roughly what one
    full daily cycle of the battery could earn per MWh before losses.
    """
    days = pd.DatetimeIndex(data.dates)
    ordered = np.sort(data.prices, axis=1)
    k = max(1, battery_hours)
    daily = pd.DataFrame(
        {
            "price": data.prices.mean(axis=1),
            "spread": ordered[:, -k:].mean(axis=1) - ordered[:, :k].mean(axis=1),
        },
        index=days,
    )
    monthly = daily.resample("MS").mean()

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, facecolor=SURFACE)
    panels = (
        ("price", "Average price (EUR/MWh)", "Czech day-ahead prices, monthly averages"),
        ("spread", f"Daily spread, {k} h (EUR/MWh)", None),
    )
    shades = {"Validation": "#ecebe7", "Test": "#dddcd6"}
    for ax, (column, ylabel, title) in zip(axes, panels, strict=True):
        _style(ax)
        for name, (lo, hi) in periods.items():
            if name in shades:
                ax.axvspan(days[lo], days[hi - 1], color=shades[name], zorder=0, linewidth=0)
        ax.plot(monthly.index, monthly[column], color=COLOURS[DQN], linewidth=2)
        ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
        ax.set_ylim(bottom=0)
        if title:
            ax.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=22)
    top = axes[0]
    for name, (lo, hi) in periods.items():
        middle = days[lo] + (days[hi - 1] - days[lo]) / 2
        top.annotate(
            name,
            (middle, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=MUTED,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
