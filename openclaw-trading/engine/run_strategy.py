import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

ENGINE_DIR = ROOT / "engine"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(ENGINE_DIR),
    )

from backtester import (
    BacktestConfig,
    Backtester,
)


EXPERIMENT_FILE = ROOT / "experiment.yaml"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_strategy(path):
    spec = (
        importlib.util
        .spec_from_file_location(
            "candidate_strategy",
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise ImportError(
            f"Cannot import strategy: {path}"
        )

    module = (
        importlib.util
        .module_from_spec(spec)
    )

    spec.loader.exec_module(module)

    if not hasattr(
        module,
        "generate_signals",
    ):
        raise AttributeError(
            "Strategy must define "
            "generate_signals(data)"
        )

    return module


def load_roll_timestamps(path):
    rolls = pd.read_csv(path)

    if "current_ts" not in rolls.columns:
        raise ValueError(
            "Roll report must contain "
            "current_ts"
        )

    return pd.to_datetime(
        rolls["current_ts"],
        utc=True,
    )


def select_split(
    data,
    split_name,
    split_config,
):
    definitions = {
        "discovery": (
            split_config[
                "discovery_start"
            ],
            split_config[
                "discovery_end"
            ],
        ),
        "validation": (
            split_config[
                "validation_start"
            ],
            split_config[
                "validation_end"
            ],
        ),
        "holdout": (
            split_config[
                "holdout_start"
            ],
            split_config[
                "holdout_end"
            ],
        ),
    }

    if split_name not in definitions:
        raise ValueError(
            f"Unknown split: {split_name}"
        )

    start, end = definitions[
        split_name
    ]

    start = pd.Timestamp(
        start,
        tz="UTC",
    )

    end = (
        pd.Timestamp(
            end,
            tz="UTC",
        )
        + pd.Timedelta(days=1)
    )

    selected = data.loc[
        (
            data["ts_event"] >= start
        )
        & (
            data["ts_event"] < end
        )
    ].copy()

    if len(selected) == 0:
        raise ValueError(
            f"Split {split_name} is empty"
        )

    return selected


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strategy",
        required=True,
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=[
            "discovery",
            "validation",
            "holdout",
        ],
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    args = parser.parse_args()

    strategy_path = Path(
        args.strategy
    ).resolve()

    output_dir = Path(
        args.output_dir
    ).resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with EXPERIMENT_FILE.open() as file:
        config = yaml.safe_load(file)

    data_file = (
        ROOT / config["data"]["file"]
    )

    expected_data_hash = config[
        "data"
    ]["sha256"]

    actual_data_hash = sha256_file(
        data_file
    )

    if (
        actual_data_hash
        != expected_data_hash
    ):
        raise ValueError(
            "Canonical data SHA-256 mismatch.\n"
            f"Expected: {expected_data_hash}\n"
            f"Actual  : {actual_data_hash}"
        )

    print()
    print("FIXED BACKTEST RUNNER")
    print("---------------------")
    print(f"Strategy : {strategy_path}")
    print(f"Split    : {args.split}")
    print(f"Data hash: {actual_data_hash}")
    print()

    data = pd.read_parquet(
        data_file
    )

    data["ts_event"] = pd.to_datetime(
        data["ts_event"],
        utc=True,
    )

    data = select_split(
        data,
        args.split,
        config["split"],
    )

    strategy = load_strategy(
        strategy_path
    )

    strategy_input_columns = config[
        "strategy_interface"
    ]["input"]

    strategy_input = data[
        strategy_input_columns
    ].copy()

    original_input = (
        strategy_input.copy(deep=True)
    )

    strategy_output = (
        strategy.generate_signals(
            strategy_input
        )
    )

    if not strategy_input.equals(
        original_input
    ):
        raise ValueError(
            "Strategy mutated its input data"
        )

    if isinstance(
        strategy_output,
        pd.Series,
    ):
        signals = strategy_output
    elif (
        isinstance(
            strategy_output,
            pd.DataFrame,
        )
        and "signal"
        in strategy_output.columns
    ):
        signals = strategy_output[
            "signal"
        ]
    else:
        raise TypeError(
            "generate_signals(data) must return "
            "a pandas Series or a DataFrame "
            "containing 'signal'"
        )

    if len(signals) != len(data):
        raise ValueError(
            "Signal length does not match "
            "market data length"
        )

    signals = pd.Series(
        signals.to_numpy(),
        index=data.index,
    )

    if signals.isna().any():
        raise ValueError(
            "Strategy returned null signals"
        )

    data["signal"] = signals

    roll_file = (
        ROOT
        / config["rolls"][
            "roll_transition_source"
        ]
    )

    roll_timestamps = (
        load_roll_timestamps(
            roll_file
        )
    )

    backtest_config = BacktestConfig(
        initial_capital=float(
            config["risk"][
                "initial_capital_gbp"
            ]
        ),
        leverage=float(
            config["leverage"][
                "target_gross_leverage"
            ]
        ),
        cost_bps_per_side=float(
            config["costs"][
                "total_assumed_cost_bps_per_side"
            ]
        ),
        maximum_drawdown=float(
            config["risk"][
                "maximum_strategy_drawdown"
            ]
        ),
        stop_on_drawdown_breach=bool(
            config["risk"][
                "stop_backtest_on_drawdown_breach"
            ]
        ),
        annualization_days=int(
            config["metrics"][
                "annualization_days"
            ]
        ),
        risk_free_rate=float(
            config["metrics"][
                "risk_free_rate"
            ]
        ),
    )

    backtester = Backtester(
        config=backtest_config,
        roll_timestamps=roll_timestamps,
    )

    result = backtester.run(
        data
    )

    metrics = result["metrics"]

    metrics["strategy_file"] = str(
        strategy_path
    )

    metrics["strategy_sha256"] = (
        sha256_file(
            strategy_path
        )
    )

    metrics["experiment_sha256"] = (
        sha256_file(
            EXPERIMENT_FILE
        )
    )

    metrics["data_sha256"] = (
        actual_data_hash
    )

    metrics["split"] = args.split

    metrics_file = (
        output_dir / "metrics.json"
    )

    equity_file = (
        output_dir / "equity.parquet"
    )

    trades_file = (
        output_dir / "trades.csv"
    )

    metrics_file.write_text(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    result["equity"].to_parquet(
        equity_file,
        index=False,
    )

    result["trades"].to_csv(
        trades_file,
        index=False,
    )

    print("BACKTEST COMPLETE")
    print("-----------------")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print()
    print(f"Metrics: {metrics_file}")
    print(f"Equity : {equity_file}")
    print(f"Trades : {trades_file}")


if __name__ == "__main__":
    main()
