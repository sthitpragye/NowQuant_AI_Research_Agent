import os
from pathlib import Path

import databento as db


DATASET = "GLBX.MDP3"
SYMBOL = "MES.v.0"
STYPE_IN = "continuous"
SCHEMA = "ohlcv-1m"
START = "2022-01-01"
END = "2026-01-01"

OUT_FILE = Path("data/raw/mes_1m.dbn")


def main():
    api_key = os.getenv("DATABENTO_API_KEY")

    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY is not set")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("MES HISTORICAL DATA DOWNLOAD")
    print("----------------------------")
    print(f"Dataset : {DATASET}")
    print(f"Symbol  : {SYMBOL}")
    print(f"stype   : {STYPE_IN}")
    print(f"Schema  : {SCHEMA}")
    print(f"Start   : {START}")
    print(f"End     : {END}")
    print()

    client = db.Historical(key=api_key)

    print("Requesting data from Databento...")

    data = client.timeseries.get_range(
        dataset=DATASET,
        symbols=[SYMBOL],
        stype_in=STYPE_IN,
        schema=SCHEMA,
        start=START,
        end=END,
    )

    print("Download complete.")
    print("Saving DBN file...")

    data.to_file(OUT_FILE)

    print(f"Saved: {OUT_FILE}")
    print(f"Size : {OUT_FILE.stat().st_size / (1024 ** 2):.2f} MB")


if __name__ == "__main__":
    main()
