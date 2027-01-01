import os

import databento as db


DATASET = "IFLL.IMPACT"
SYMBOL = "Z.v.0"
STYPE_IN = "continuous"
SCHEMA = "ohlcv-1m"
START = "2023-01-01"
END = "2026-07-01"


def main():
    api_key = os.getenv("DATABENTO_API_KEY")

    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY is not set")

    client = db.Historical(key=api_key)

    cost = client.metadata.get_cost(
        dataset=DATASET,
        symbols=[SYMBOL],
        stype_in=STYPE_IN,
        schema=SCHEMA,
        start=START,
        end=END,
    )

    print()
    print("FTSE 100 FUTURES DATA REQUEST")
    print("-----------------------------")
    print(f"Dataset : {DATASET}")
    print(f"Symbol  : {SYMBOL}")
    print(f"stype   : {STYPE_IN}")
    print(f"Schema  : {SCHEMA}")
    print(f"Start   : {START}")
    print(f"End     : {END}")
    print()
    print(f"Estimated cost: ${cost:.2f}")


if __name__ == "__main__":
    main()
