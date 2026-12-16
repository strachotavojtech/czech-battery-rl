"""Out-of-sample comparison of the agent against every baseline."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import baselines as bl
from .battery import BatteryParams
from .config import Config
from .dqn import DQNAgent
from .features import PriceData
from .forecast import RidgeForecaster, naive_forecast
from .train import run_agent

ORACLE = "Perfect foresight (upper bound)"
RIDGE_LP = "Ridge forecast + optimiser"
NAIVE_LP = "Naive forecast + optimiser"
CLOCK = "Fixed clock rule"
DQN = "DQN agent"
IMITATION = "Imitation agent"


def summarise(trajectories: list[bl.Trajectory], p: BatteryParams, n_days: int) -> pd.DataFrame:
    """One row per strategy: profit, share of the optimum, and how hard it cycles."""
    years = n_days / 365.25
    rows = []
    for t in trajectories:
        total = float(t.hourly_profit(p).sum())
        rows.append(
            {
                "strategy": t.name,
                "profit_eur": total,
                "eur_per_mw_year": total / p.power_mw / years,
                "cycles_per_day": float(t.sold.sum() / p.eta_discharge / p.capacity_mwh / n_days),
            }
        )
    table = pd.DataFrame(rows).set_index("strategy")
    if ORACLE in table.index:
        table["pct_of_optimum"] = 100 * table["profit_eur"] / table.loc[ORACLE, "profit_eur"]
    return table


def evaluate(
    cfg: Config,
    data: PriceData,
    checkpoints: dict[str, dict[int, Path]],
    day_range: tuple[int, int],
    fit_range: tuple[int, int],
) -> tuple[pd.DataFrame, list[bl.Trajectory]]:
    """Run all strategies over ``day_range``.

    ``checkpoints`` maps a learned strategy's display name to its
    ``{seed: checkpoint path}``. Learned strategies are reported as the mean
    across seeds with the spread, never as the luckiest run.
    """
    p = cfg.battery
    n_days = day_range[1] - day_range[0]
    trajectories = [
        bl.perfect_foresight(data, p, day_range),
        bl.forecast_then_optimise(data, p, day_range, RidgeForecaster(), RIDGE_LP),
        bl.forecast_then_optimise(data, p, day_range, naive_forecast, NAIVE_LP),
        bl.clock_rule(data, p, day_range, fit_range),
    ]
    table = summarise(trajectories, p, n_days)
    optimum = table.loc[ORACLE, "profit_eur"]

    for label, by_seed in checkpoints.items():
        runs = [
            run_agent(DQNAgent.load(path), data, p, day_range, f"{label} (seed {seed})")
            for seed, path in sorted(by_seed.items())
        ]
        if not runs:
            continue
        rows = summarise(runs, p, n_days)
        rows["pct_of_optimum"] = 100 * rows["profit_eur"] / optimum
        mean = rows.mean()
        mean.name = f"{label} (mean of {len(runs)} seeds)" if len(runs) > 1 else label
        mean["pct_std_across_seeds"] = float(rows["pct_of_optimum"].std(ddof=0))
        table = pd.concat([table, mean.to_frame().T])
        # keep the median-profit seed as the representative trajectory for plots
        median = rows["profit_eur"].sort_values().index[len(runs) // 2]
        representative = next(r for r in runs if r.name == median)
        representative.name = label
        trajectories.append(representative)
    return table, trajectories


def to_markdown(table: pd.DataFrame, period: str, data_note: str) -> str:
    lines = [
        f"Test period: {period}. {data_note}",
        "",
        "| Strategy | Profit (EUR) | EUR per MW-year | % of optimum | Cycles/day |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in table.iterrows():
        pct = f"{row['pct_of_optimum']:.1f}"
        std = row.get("pct_std_across_seeds")
        if std is not None and not pd.isna(std):
            pct += f" ± {std:.1f}"
        lines.append(
            f"| {name} | {row['profit_eur']:,.0f} | {row['eur_per_mw_year']:,.0f} "
            f"| {pct} | {row['cycles_per_day']:.2f} |"
        )
    return "\n".join(lines) + "\n"


TABLE_START, TABLE_END = "<!-- TABLE:START -->", "<!-- TABLE:END -->"


def update_readme(readme: str | Path, table_markdown: str) -> bool:
    """Replace the text between the table markers in the README.

    Returns False (and changes nothing) when the file or the markers are missing,
    so running the evaluation outside the repository never fails because of this.
    """
    readme = Path(readme)
    if not readme.exists():
        return False
    # newline="" keeps the file's own line endings, so on Windows the update
    # does not turn every line into a change in git.
    with readme.open(encoding="utf-8", newline="") as f:
        text = f.read()
    pattern = re.compile(re.escape(TABLE_START) + ".*?" + re.escape(TABLE_END), re.DOTALL)
    if not pattern.search(text):
        return False
    eol = "\r\n" if "\r\n" in text else "\n"
    body = eol.join(table_markdown.strip().splitlines())
    block = f"{TABLE_START}{eol}{body}{eol}{TABLE_END}"
    with readme.open("w", encoding="utf-8", newline="") as f:
        f.write(pattern.sub(lambda _: block, text, count=1))
    return True
