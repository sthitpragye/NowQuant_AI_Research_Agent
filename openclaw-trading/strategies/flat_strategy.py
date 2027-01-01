import pandas as pd


def generate_signals(data):
    return pd.Series(
        0,
        index=data.index,
        dtype=int,
        name="signal",
    )
