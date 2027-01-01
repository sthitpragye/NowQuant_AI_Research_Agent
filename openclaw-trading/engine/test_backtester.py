import sys
from pathlib import Path

import numpy as np
import pandas as pd


ENGINE_DIR = Path(__file__).resolve().parent

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(ENGINE_DIR),
    )


from backtester import (
    BacktestConfig,
    Backtester,
)


def make_config(
    leverage=1.0,
    cost_bps=0.0,
    maximum_drawdown=1.0,
):
    return BacktestConfig(
        initial_capital=100000.0,
        leverage=leverage,
        cost_bps_per_side=cost_bps,
        maximum_drawdown=maximum_drawdown,
        stop_on_drawdown_breach=True,
        annualization_days=252,
        risk_free_rate=0.0,
    )


def make_data(
    opens,
    signals,
):
    opens = np.asarray(
        opens,
        dtype=float,
    )

    return pd.DataFrame(
        {
            "ts_event": pd.date_range(
                "2025-01-01",
                periods=len(opens),
                freq="1min",
                tz="UTC",
            ),
            "open": opens,
            "high": opens,
            "low": opens,
            "close": opens,
            "volume": np.ones(
                len(opens),
                dtype=int,
            ),
            "signal": np.asarray(
                signals,
                dtype=int,
            ),
        }
    )


def run_test(
    data,
    leverage=1.0,
    cost_bps=0.0,
    maximum_drawdown=1.0,
    roll_timestamps=None,
):
    engine = Backtester(
        config=make_config(
            leverage=leverage,
            cost_bps=cost_bps,
            maximum_drawdown=(
                maximum_drawdown
            ),
        ),
        roll_timestamps=(
            []
            if roll_timestamps is None
            else roll_timestamps
        ),
    )

    return engine.run(data)


def assert_close(
    actual,
    expected,
    tolerance=1e-10,
):
    if not np.isclose(
        actual,
        expected,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise AssertionError(
            f"Expected {expected}, "
            f"got {actual}"
        )


def test_flat():
    result = run_test(
        make_data(
            opens=[
                100,
                101,
                102,
            ],
            signals=[
                0,
                0,
                0,
            ],
        )
    )

    assert_close(
        result["metrics"]["final_equity"],
        100000.0,
    )

    assert (
        result["metrics"]["trade_count"]
        == 0
    )


def test_long_next_bar_execution():
    result = run_test(
        make_data(
            opens=[
                100,
                100,
                110,
                110,
            ],
            signals=[
                1,
                1,
                0,
                0,
            ],
        )
    )

    assert_close(
        result["metrics"]["final_equity"],
        110000.0,
    )

    assert (
        result["metrics"]["trade_count"]
        == 1
    )

    assert_close(
        result["trades"].iloc[0][
            "net_return"
        ],
        0.10,
    )


def test_short_next_bar_execution():
    result = run_test(
        make_data(
            opens=[
                100,
                100,
                90,
                90,
            ],
            signals=[
                -1,
                -1,
                0,
                0,
            ],
        )
    )

    assert_close(
        result["metrics"]["final_equity"],
        110000.0,
    )

    assert (
        result["metrics"]["trade_count"]
        == 1
    )

    assert_close(
        result["trades"].iloc[0][
            "net_return"
        ],
        0.10,
    )


def test_cost_accounting():
    result = run_test(
        make_data(
            opens=[
                100,
                100,
                100,
            ],
            signals=[
                1,
                0,
                0,
            ],
        ),
        leverage=1.0,
        cost_bps=10.0,
    )

    expected = (
        100000.0
        * 0.999
        * 0.999
    )

    assert_close(
        result["metrics"]["final_equity"],
        expected,
    )

    assert_close(
        result["trades"].iloc[0][
            "net_return"
        ],
        expected / 100000.0 - 1.0,
    )


def test_reversal_accounting():
    result = run_test(
        make_data(
            opens=[
                100,
                100,
                110,
                100,
                100,
            ],
            signals=[
                1,
                -1,
                0,
                0,
                0,
            ],
        ),
        leverage=1.0,
        cost_bps=0.0,
    )

    assert_close(
        result["metrics"]["final_equity"],
        120000.0,
    )

    assert (
        result["metrics"]["trade_count"]
        == 2
    )

    assert_close(
        result["trades"].iloc[0][
            "net_return"
        ],
        0.10,
    )

    assert_close(
        result["trades"].iloc[1][
            "net_return"
        ],
        120000.0 / 110000.0 - 1.0,
    )


def test_end_of_split_closure():
    result = run_test(
        make_data(
            opens=[
                100,
                100,
                110,
            ],
            signals=[
                1,
                1,
                1,
            ],
        ),
        leverage=1.0,
        cost_bps=0.0,
    )

    assert (
        result["metrics"]["trade_count"]
        == 1
    )

    assert (
        result["trades"].iloc[0][
            "exit_reason"
        ]
        == "end_of_split"
    )

    assert_close(
        result["metrics"]["final_equity"],
        110000.0,
    )


def test_roll_flattening():
    data = make_data(
        opens=[
            100,
            100,
            110,
            200,
        ],
        signals=[
            1,
            1,
            1,
            1,
        ],
    )

    roll_timestamp = data.loc[
        2,
        "ts_event",
    ]

    result = run_test(
        data,
        leverage=1.0,
        cost_bps=0.0,
        roll_timestamps=[
            roll_timestamp
        ],
    )

    assert_close(
        result["metrics"]["final_equity"],
        110000.0,
    )

    assert (
        result["trades"].iloc[0][
            "exit_reason"
        ]
        == "roll_transition"
    )


def main():
    tests = [
        test_flat,
        test_long_next_bar_execution,
        test_short_next_bar_execution,
        test_cost_accounting,
        test_reversal_accounting,
        test_end_of_split_closure,
        test_roll_flattening,
    ]

    print()
    print("BACKTEST ENGINE TESTS")
    print("---------------------")

    for test in tests:
        test()

        print(
            f"PASS: {test.__name__}"
        )

    print()
    print(
        f"ALL {len(tests)} TESTS PASSED"
    )


if __name__ == "__main__":
    main()
