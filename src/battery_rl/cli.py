"""Command line: ``battery-rl download | synth | train | imitate | evaluate``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import data as data_mod
from .baselines import perfect_foresight
from .config import Config, load_config
from .evaluate import DQN, IMITATION, evaluate, to_markdown, update_readme
from .features import PriceData


def _prepare(cfg: Config, data_path: str | None):
    path = data_path or cfg.data.path
    data = PriceData.from_series(data_mod.load_prices(path, cfg.data.timezone))
    train = data.day_range(None, cfg.split.train_end)
    val_start = pd.Timestamp(cfg.split.train_end) + pd.Timedelta(days=1)
    val = data.day_range(str(val_start.date()), cfg.split.val_end)
    test_start = pd.Timestamp(cfg.split.val_end) + pd.Timedelta(days=1)
    test = data.day_range(str(test_start.date()), None)
    return path, data, train, val, test


def _checkpoints(run_dir: Path, kind: str) -> dict[int, Path]:
    found = {}
    for path in sorted((run_dir / kind).glob("seed_*/best.pt")):
        found[int(path.parent.name.split("_")[1])] = path
    return found


def cmd_download(args, cfg: Config) -> None:
    data_mod.download(cfg.data.bidding_zone, cfg.data.start, args.end, args.data or cfg.data.path)


def cmd_synth(args, cfg: Config) -> None:
    out = args.data or "data/synthetic.csv"
    data_mod.save_synthetic(out, seed=args.seed)
    print(f"wrote synthetic stand-in prices to {out} (not market data)")


def cmd_train(args, cfg: Config) -> None:
    from .train import train_one_seed

    _, data, train, val, _ = _prepare(cfg, args.data)
    for seed in args.seeds or cfg.dqn.seeds:
        print(f"training DQN, seed {seed}")
        train_one_seed(cfg, data, train, val, seed, Path(args.run_dir) / "dqn" / f"seed_{seed}")


def cmd_imitate(args, cfg: Config) -> None:
    from .imitate import train_imitation

    _, data, train, val, _ = _prepare(cfg, args.data)
    for seed in args.seeds or cfg.dqn.seeds:
        print(f"training imitation agent, seed {seed}")
        train_imitation(
            cfg, data, train, val, seed, Path(args.run_dir) / "imitation" / f"seed_{seed}"
        )


def cmd_evaluate(args, cfg: Config) -> None:
    from . import plots

    path, data, train, val, test = _prepare(cfg, args.data)
    run_dir, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = {
        DQN: _checkpoints(run_dir, "dqn"),
        IMITATION: _checkpoints(run_dir, "imitation"),
    }
    table, trajectories = evaluate(cfg, data, checkpoints, test, train)

    first, last = data.dates[test[0]], data.dates[test[1] - 1]
    synthetic = "synthetic" in Path(path).name
    note = (
        "**Synthetic stand-in prices — these are not market results.**"
        if synthetic
        else f"Czech ({cfg.data.bidding_zone}) day-ahead prices."
    )
    markdown = to_markdown(table, f"{first.date()} to {last.date()}", note)
    (out / "results.md").write_text(markdown, encoding="utf-8")
    table.to_csv(out / "metrics.csv")
    print(markdown)
    if not synthetic and not args.no_readme and update_readme("README.md", markdown):
        print("results table in README.md updated")

    battery_hours = round(cfg.battery.capacity_mwh / cfg.battery.power_mw)
    periods = {"Training": train, "Validation": val, "Test": test}
    plots.price_history(data, battery_hours, periods, out / "prices.png")
    plots.cumulative_profit(trajectories, cfg.battery, first, out / "cumulative_profit.png")
    plots.example_week(
        trajectories, cfg.battery, first, min(28, max(0, test[1] - test[0] - 7)), out / "week.png"
    )
    histories = {
        seed: json.loads((ckpt.parent / "history.json").read_text(encoding="utf-8"))
        for seed, ckpt in checkpoints[DQN].items()
        if (ckpt.parent / "history.json").exists()
    }
    if histories:
        optimum_val = float(
            perfect_foresight(data, cfg.battery, val).hourly_profit(cfg.battery).sum()
        )
        plots.training_curves(histories, optimum_val, out / "training.png")
    print(f"figures and tables written to {out}/")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="battery-rl", description=__doc__)
    parser.add_argument("--config", default=None, help="YAML config (default: built-in defaults)")
    parser.add_argument("--data", default=None, help="price CSV, overrides the config")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("download", help="download real day-ahead prices")
    s.add_argument("--end", default=None, help="last date, default today")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("synth", help="write synthetic stand-in prices for smoke tests")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synth)

    for name, func, text in (
        ("train", cmd_train, "train the DQN agent"),
        ("imitate", cmd_imitate, "train the imitation agent"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("--seeds", type=int, nargs="*", default=None)
        s.add_argument("--run-dir", default="runs")
        s.set_defaults(func=func)

    s = sub.add_parser("evaluate", help="compare all strategies on the test period")
    s.add_argument("--run-dir", default="runs")
    s.add_argument("--out", default="results")
    s.add_argument(
        "--no-readme", action="store_true", help="do not write the results table into README.md"
    )
    s.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    config_path = args.config or (
        "configs/default.yaml" if Path("configs/default.yaml").exists() else None
    )
    args.func(args, load_config(config_path))


if __name__ == "__main__":
    main()
