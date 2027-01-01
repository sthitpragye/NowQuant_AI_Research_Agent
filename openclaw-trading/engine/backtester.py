from dataclasses import dataclass

import numpy as np
import pandas as pd

from metrics import calculate_metrics


@dataclass
class BacktestConfig:
    initial_capital: float
    leverage: float
    cost_bps_per_side: float
    maximum_drawdown: float
    stop_on_drawdown_breach: bool
    annualization_days: int
    risk_free_rate: float


class Backtester:
    ALLOWED_SIGNALS = {-1, 0, 1}

    def __init__(
        self,
        config,
        roll_timestamps,
    ):
        self.config = config

        self.roll_timestamps = set(
            pd.to_datetime(
                list(roll_timestamps),
                utc=True,
            )
        )

    def _validate_data(self, data):
        required = {
            "ts_event",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "signal",
        }

        missing = (
            required - set(data.columns)
        )

        if missing:
            raise ValueError(
                "Backtest input missing columns: "
                f"{sorted(missing)}"
            )

        if data["ts_event"].duplicated().any():
            raise ValueError(
                "Duplicate timestamps found in "
                "backtest input"
            )

        if data["ts_event"].isna().any():
            raise ValueError(
                "Null timestamps found"
            )

        market_signal_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "signal",
        ]

        if data[
            market_signal_columns
        ].isna().any().any():
            null_counts = (
                data[
                    market_signal_columns
                ]
                .isna()
                .sum()
            )

            null_counts = null_counts.loc[
                null_counts > 0
            ]

            raise ValueError(
                "Null market or signal values "
                "found:\n"
                f"{null_counts}"
            )

        signals = set(
            data["signal"]
            .astype(int)
            .unique()
        )

        invalid = (
            signals - self.ALLOWED_SIGNALS
        )

        if invalid:
            raise ValueError(
                "Invalid signal values: "
                f"{sorted(invalid)}"
            )

        non_integer_signal = (
            data["signal"]
            != data["signal"].astype(int)
        )

        if non_integer_signal.any():
            raise ValueError(
                "Signals must be exactly "
                "-1, 0, or 1"
            )

    def run(self, data):
        data = data.copy()

        data["ts_event"] = pd.to_datetime(
            data["ts_event"],
            utc=True,
        )

        data = (
            data
            .sort_values("ts_event")
            .reset_index(drop=True)
        )

        self._validate_data(data)

        if len(data) < 2:
            raise ValueError(
                "At least two bars are required"
            )

        timestamps = data[
            "ts_event"
        ].to_numpy()

        opens = data[
            "open"
        ].to_numpy(dtype=float)

        signals = data[
            "signal"
        ].to_numpy(dtype=int)

        equity = float(
            self.config.initial_capital
        )

        peak_equity = equity

        position = 0

        entry_price = None
        entry_timestamp = None
        entry_equity_before_cost = None
        entry_equity_after_cost = None

        cost_rate = (
            self.config.cost_bps_per_side
            / 10000.0
        )

        leverage = float(
            self.config.leverage
        )

        equity_records = [
            {
                "ts_event": data.loc[
                    0,
                    "ts_event",
                ],
                "equity": equity,
                "position": position,
            }
        ]

        trades = []

        turnover = 0.0

        stopped = False
        stop_reason = None

        def close_trade(
            exit_timestamp,
            exit_price,
            exit_reason,
            exit_equity_after_cost,
        ):
            if position == 0:
                return

            if entry_equity_before_cost is None:
                raise RuntimeError(
                    "Open position has no "
                    "entry equity"
                )

            net_trade_return = (
                exit_equity_after_cost
                / entry_equity_before_cost
                - 1.0
            )

            gross_trade_return = (
                position
                * leverage
                * (
                    exit_price
                    / entry_price
                    - 1.0
                )
            )

            trades.append(
                {
                    "entry_timestamp":
                        entry_timestamp,
                    "exit_timestamp":
                        exit_timestamp,
                    "position":
                        int(position),
                    "entry_price":
                        float(entry_price),
                    "exit_price":
                        float(exit_price),
                    "entry_equity_before_cost":
                        float(
                            entry_equity_before_cost
                        ),
                    "entry_equity_after_cost":
                        float(
                            entry_equity_after_cost
                        ),
                    "exit_equity_after_cost":
                        float(
                            exit_equity_after_cost
                        ),
                    "gross_return":
                        float(
                            gross_trade_return
                        ),
                    "net_return":
                        float(
                            net_trade_return
                        ),
                    "exit_reason":
                        exit_reason,
                }
            )

        for i in range(
            1,
            len(data),
        ):
            previous_open = opens[i - 1]
            current_open = opens[i]

            current_timestamp = pd.Timestamp(
                timestamps[i]
            )

            if previous_open <= 0:
                raise ValueError(
                    "Non-positive previous open at "
                    f"row {i - 1}"
                )

            if current_open <= 0:
                raise ValueError(
                    "Non-positive current open at "
                    f"row {i}"
                )

            if position != 0:
                market_return = (
                    current_open
                    / previous_open
                    - 1.0
                )

                equity *= (
                    1.0
                    + position
                    * leverage
                    * market_return
                )

            if equity <= 0:
                equity = 0.0

                if position != 0:
                    close_trade(
                        exit_timestamp=(
                            current_timestamp
                        ),
                        exit_price=current_open,
                        exit_reason=(
                            "equity_depleted"
                        ),
                        exit_equity_after_cost=(
                            equity
                        ),
                    )

                position = 0

                stopped = True
                stop_reason = (
                    "equity_depleted"
                )

                equity_records.append(
                    {
                        "ts_event":
                            current_timestamp,
                        "equity": equity,
                        "position": position,
                    }
                )

                break

            target_position = int(
                signals[i - 1]
            )

            is_roll_transition = (
                current_timestamp
                in self.roll_timestamps
            )

            if is_roll_transition:
                target_position = 0

            if (
                target_position
                != position
            ):
                old_position = position

                sides = abs(
                    target_position
                    - old_position
                )

                equity_before_cost = equity

                transaction_cost_return = (
                    sides
                    * leverage
                    * cost_rate
                )

                equity *= (
                    1.0
                    - transaction_cost_return
                )

                turnover += (
                    sides
                    * leverage
                )

                if old_position != 0:
                    close_trade(
                        exit_timestamp=(
                            current_timestamp
                        ),
                        exit_price=current_open,
                        exit_reason=(
                            "roll_transition"
                            if is_roll_transition
                            else "signal"
                        ),
                        exit_equity_after_cost=(
                            equity
                        ),
                    )

                position = target_position

                if position != 0:
                    if old_position == 0:
                        entry_equity_before_cost = (
                            equity_before_cost
                        )
                    else:
                        reversal_entry_cost_return = (
                            leverage
                            * cost_rate
                        )

                        if (
                            1.0
                            - reversal_entry_cost_return
                            <= 0
                        ):
                            raise ValueError(
                                "Entry transaction cost "
                                "depletes equity"
                            )

                        entry_equity_before_cost = (
                            equity
                            / (
                                1.0
                                - reversal_entry_cost_return
                            )
                        )

                    entry_price = float(
                        current_open
                    )

                    entry_timestamp = (
                        current_timestamp
                    )

                    entry_equity_after_cost = float(
                        equity
                    )

                else:
                    entry_price = None
                    entry_timestamp = None
                    entry_equity_before_cost = None
                    entry_equity_after_cost = None

            peak_equity = max(
                peak_equity,
                equity,
            )

            current_drawdown = (
                1.0
                - equity / peak_equity
            )

            equity_records.append(
                {
                    "ts_event":
                        current_timestamp,
                    "equity": equity,
                    "position": position,
                }
            )

            if (
                self.config.stop_on_drawdown_breach
                and current_drawdown
                >= self.config.maximum_drawdown
            ):
                if position != 0:
                    exit_cost_return = (
                        leverage
                        * cost_rate
                    )

                    equity *= (
                        1.0
                        - exit_cost_return
                    )

                    turnover += leverage

                    close_trade(
                        exit_timestamp=(
                            current_timestamp
                        ),
                        exit_price=current_open,
                        exit_reason=(
                            "maximum_drawdown_breach"
                        ),
                        exit_equity_after_cost=(
                            equity
                        ),
                    )

                    position = 0

                    equity_records[-1][
                        "equity"
                    ] = equity

                    equity_records[-1][
                        "position"
                    ] = position

                stopped = True
                stop_reason = (
                    "maximum_drawdown_breach"
                )

                break

        if (
            not stopped
            and position != 0
        ):
            final_timestamp = pd.Timestamp(
                timestamps[
                    len(equity_records) - 1
                ]
            )

            final_open = opens[
                len(equity_records) - 1
            ]

            exit_cost_return = (
                leverage
                * cost_rate
            )

            equity *= (
                1.0
                - exit_cost_return
            )

            turnover += leverage

            close_trade(
                exit_timestamp=final_timestamp,
                exit_price=final_open,
                exit_reason="end_of_split",
                exit_equity_after_cost=equity,
            )

            position = 0

            equity_records[-1][
                "equity"
            ] = equity

            equity_records[-1][
                "position"
            ] = position

        equity_df = pd.DataFrame(
            equity_records
        )

        daily_equity = (
            equity_df
            .set_index("ts_event")[
                "equity"
            ]
            .resample("1D")
            .last()
            .dropna()
        )

        metrics = calculate_metrics(
            equity=equity_df["equity"],
            daily_equity=daily_equity,
            trades=trades,
            turnover=turnover,
            initial_capital=(
                self.config.initial_capital
            ),
            annualization_days=(
                self.config.annualization_days
            ),
            risk_free_rate=(
                self.config.risk_free_rate
            ),
        )

        metrics["stopped_early"] = bool(
            stopped
        )

        metrics["stop_reason"] = (
            stop_reason
        )

        metrics["bars_processed"] = int(
            len(equity_df)
        )

        metrics["bars_available"] = int(
            len(data)
        )

        return {
            "metrics": metrics,
            "equity": equity_df,
            "trades": pd.DataFrame(
                trades
            ),
        }
