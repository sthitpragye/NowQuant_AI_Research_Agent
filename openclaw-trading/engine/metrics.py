import math

import numpy as np
import pandas as pd


def _safe_float(value):
    value = float(value)

    if not np.isfinite(value):
        return None

    return value


def calculate_drawdown(equity):
    equity = pd.Series(
        equity,
        dtype=float,
    )

    running_max = equity.cummax()

    drawdown = (
        equity / running_max
    ) - 1.0

    return drawdown


def calculate_metrics(
    equity,
    daily_equity,
    trades,
    turnover,
    initial_capital,
    annualization_days=252,
    risk_free_rate=0.0,
):
    equity = pd.Series(
        equity,
        dtype=float,
    )

    daily_equity = pd.Series(
        daily_equity,
        dtype=float,
    ).dropna()

    if len(equity) == 0:
        raise ValueError(
            "Equity series is empty"
        )

    final_equity = float(
        equity.iloc[-1]
    )

    total_return = (
        final_equity / initial_capital
    ) - 1.0

    daily_returns = (
        daily_equity
        .pct_change()
        .dropna()
    )

    if len(daily_returns) > 0:
        years = (
            len(daily_returns)
            / annualization_days
        )
    else:
        years = 0.0

    if (
        years > 0
        and final_equity > 0
        and initial_capital > 0
    ):
        annualized_return = (
            (
                final_equity
                / initial_capital
            )
            ** (1.0 / years)
        ) - 1.0
    else:
        annualized_return = np.nan

    if len(daily_returns) > 1:
        annualized_volatility = (
            daily_returns.std(
                ddof=1
            )
            * math.sqrt(
                annualization_days
            )
        )
    else:
        annualized_volatility = np.nan

    daily_risk_free = (
        risk_free_rate
        / annualization_days
    )

    excess_returns = (
        daily_returns
        - daily_risk_free
    )

    if (
        len(excess_returns) > 1
        and excess_returns.std(
            ddof=1
        ) > 0
    ):
        sharpe_ratio = (
            excess_returns.mean()
            / excess_returns.std(
                ddof=1
            )
            * math.sqrt(
                annualization_days
            )
        )
    else:
        sharpe_ratio = np.nan

    downside_returns = excess_returns.loc[
        excess_returns < 0
    ]

    if (
        len(downside_returns) > 1
        and downside_returns.std(
            ddof=1
        ) > 0
    ):
        sortino_ratio = (
            excess_returns.mean()
            / downside_returns.std(
                ddof=1
            )
            * math.sqrt(
                annualization_days
            )
        )
    else:
        sortino_ratio = np.nan

    drawdown = calculate_drawdown(
        equity
    )

    maximum_drawdown = abs(
        float(drawdown.min())
    )

    if (
        maximum_drawdown > 0
        and np.isfinite(
            annualized_return
        )
    ):
        calmar_ratio = (
            annualized_return
            / maximum_drawdown
        )
    else:
        calmar_ratio = np.nan

    trade_count = len(trades)

    if trade_count > 0:
        trade_returns = np.asarray(
            [
                trade["net_return"]
                for trade in trades
            ],
            dtype=float,
        )

        winning_returns = trade_returns[
            trade_returns > 0
        ]

        losing_returns = trade_returns[
            trade_returns < 0
        ]

        win_rate = float(
            np.mean(
                trade_returns > 0
            )
        )

        gross_profit = float(
            winning_returns.sum()
        )

        gross_loss = abs(
            float(
                losing_returns.sum()
            )
        )

        if gross_loss > 0:
            profit_factor = (
                gross_profit
                / gross_loss
            )
        elif gross_profit > 0:
            profit_factor = np.inf
        else:
            profit_factor = np.nan

        average_trade_return = float(
            trade_returns.mean()
        )

    else:
        win_rate = np.nan
        profit_factor = np.nan
        average_trade_return = np.nan

    return {
        "total_return": _safe_float(
            total_return
        ),
        "annualized_return": _safe_float(
            annualized_return
        ),
        "annualized_volatility": _safe_float(
            annualized_volatility
        ),
        "sharpe_ratio": _safe_float(
            sharpe_ratio
        ),
        "sortino_ratio": _safe_float(
            sortino_ratio
        ),
        "maximum_drawdown": _safe_float(
            maximum_drawdown
        ),
        "calmar_ratio": _safe_float(
            calmar_ratio
        ),
        "trade_count": int(
            trade_count
        ),
        "win_rate": _safe_float(
            win_rate
        ),
        "profit_factor": _safe_float(
            profit_factor
        ),
        "average_trade_return": _safe_float(
            average_trade_return
        ),
        "turnover": _safe_float(
            turnover
        ),
        "initial_capital": _safe_float(
            initial_capital
        ),
        "final_equity": _safe_float(
            final_equity
        ),
    }
