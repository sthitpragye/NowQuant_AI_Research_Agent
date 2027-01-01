import hashlib
import json
from pathlib import Path

import pandas as pd


INPUT_FILE = Path(
    "data/processed/ftse_100_1m_clean.parquet"
)

OUTPUT_FILE = Path(
    "data/processed/ftse_100_1m_canonical_v2.parquet"
)

SUMMARY_FILE = Path(
    "reports/ftse_canonical_v2_summary.json"
)

REMOVED_FILE = Path(
    "reports/ftse_undefined_ohlc_rows.csv"
)

HASH_FILE = Path(
    "reports/ftse_100_1m_canonical_v2_sha256.txt"
)

OHLC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    print()
    print("FTSE CANONICAL V2 CLEANING")
    print("--------------------------")
    print(f"Input : {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Reading canonical v1 dataset...")

    data = pd.read_parquet(
        INPUT_FILE
    )

    data["ts_event"] = pd.to_datetime(
        data["ts_event"],
        utc=True,
    )

    rows_before = len(data)

    undefined_mask = (
        data[OHLC_COLUMNS]
        .isna()
        .any(axis=1)
    )

    undefined_rows = data.loc[
        undefined_mask
    ].copy()

    print(
        "Undefined OHLC rows identified: "
        f"{len(undefined_rows):,}"
    )

    null_pattern = (
        undefined_rows[
            OHLC_COLUMNS
        ]
        .isna()
        .value_counts()
    )

    print()
    print("Undefined OHLC patterns:")
    print(null_pattern)
    print()

    cleaned = data.loc[
        ~undefined_mask
    ].copy()

    cleaned = (
        cleaned
        .sort_values("ts_event")
        .reset_index(drop=True)
    )

    rows_after = len(cleaned)

    if cleaned[
        OHLC_COLUMNS
    ].isna().any().any():
        raise ValueError(
            "OHLC nulls remain after cleaning"
        )

    if cleaned[
        "volume"
    ].isna().any():
        raise ValueError(
            "Volume nulls remain"
        )

    if cleaned[
        "ts_event"
    ].duplicated().any():
        raise ValueError(
            "Duplicate timestamps remain"
        )

    invalid_ohlc = (
        (
            cleaned["high"]
            < cleaned["low"]
        )
        | (
            cleaned["high"]
            < cleaned["open"]
        )
        | (
            cleaned["high"]
            < cleaned["close"]
        )
        | (
            cleaned["low"]
            > cleaned["open"]
        )
        | (
            cleaned["low"]
            > cleaned["close"]
        )
    )

    if invalid_ohlc.any():
        raise ValueError(
            "Invalid OHLC relationships remain"
        )

    if (
        cleaned["volume"] < 0
    ).any():
        raise ValueError(
            "Negative volume remains"
        )

    print("Saving removed-row audit file...")

    undefined_rows.to_csv(
        REMOVED_FILE,
        index=False,
    )

    print("Saving canonical v2 Parquet...")

    cleaned.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    output_hash = sha256_file(
        OUTPUT_FILE
    )

    summary = {
        "input_file": str(
            INPUT_FILE
        ),
        "output_file": str(
            OUTPUT_FILE
        ),
        "cleaning_rule": (
            "drop rows where any of "
            "open/high/low/close is undefined"
        ),
        "undefined_price_interpretation": (
            "Databento UNDEF_PRICE represented "
            "as NaN in pandas"
        ),
        "rows_before": int(
            rows_before
        ),
        "undefined_ohlc_rows_removed": int(
            len(undefined_rows)
        ),
        "rows_after": int(
            rows_after
        ),
        "timestamp_start": str(
            cleaned["ts_event"].min()
        ),
        "timestamp_end": str(
            cleaned["ts_event"].max()
        ),
        "remaining_publishers": sorted(
            cleaned[
                "publisher_id"
            ]
            .unique()
            .astype(int)
            .tolist()
        ),
        "unique_instrument_ids": int(
            cleaned[
                "instrument_id"
            ].nunique()
        ),
        "duplicate_timestamps": int(
            cleaned[
                "ts_event"
            ].duplicated().sum()
        ),
        "null_open": int(
            cleaned["open"]
            .isna()
            .sum()
        ),
        "null_high": int(
            cleaned["high"]
            .isna()
            .sum()
        ),
        "null_low": int(
            cleaned["low"]
            .isna()
            .sum()
        ),
        "null_close": int(
            cleaned["close"]
            .isna()
            .sum()
        ),
        "null_volume": int(
            cleaned["volume"]
            .isna()
            .sum()
        ),
        "invalid_ohlc_rows": int(
            invalid_ohlc.sum()
        ),
        "negative_volume_rows": int(
            (
                cleaned["volume"] < 0
            ).sum()
        ),
        "sha256": output_hash,
    }

    SUMMARY_FILE.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    HASH_FILE.write_text(
        f"{output_hash}  {OUTPUT_FILE}\n"
    )

    print()
    print("CANONICAL V2 COMPLETE")
    print("---------------------")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print(f"Removed rows: {REMOVED_FILE}")
    print(f"Summary     : {SUMMARY_FILE}")
    print(f"SHA-256     : {HASH_FILE}")


if __name__ == "__main__":
    main()
