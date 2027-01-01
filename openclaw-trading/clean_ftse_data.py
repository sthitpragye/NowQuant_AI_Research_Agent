from pathlib import Path
import hashlib
import json

import pandas as pd


INPUT_FILE = Path(
    "data/processed/ftse_100_1m.parquet"
)

OUTPUT_FILE = Path(
    "data/processed/ftse_100_1m_clean.parquet"
)

REPORT_DIR = Path("reports")

SUMMARY_FILE = REPORT_DIR / "ftse_cleaning_summary.json"
HASH_FILE = REPORT_DIR / "ftse_100_1m_clean_sha256.txt"
PUBLISHER_REPORT = REPORT_DIR / "ftse_publisher_counts.csv"

ON_MARKET_PUBLISHER_ID = 99
OFF_MARKET_PUBLISHER_ID = 100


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
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("FTSE 100 CANONICAL DATA CLEANING")
    print("--------------------------------")
    print(f"Input : {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    print("Reading initial processed dataset...")

    data = pd.read_parquet(INPUT_FILE)

    required_columns = {
        "ts_event",
        "publisher_id",
        "instrument_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    missing_columns = (
        required_columns - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    data["ts_event"] = pd.to_datetime(
        data["ts_event"],
        utc=True,
    )

    rows_before = len(data)

    print(f"Rows before cleaning: {rows_before:,}")
    print()

    print("Publisher counts before filtering:")
    print(
        data["publisher_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    publisher_counts = (
        data.groupby("publisher_id")
        .size()
        .rename("row_count")
        .reset_index()
        .sort_values("publisher_id")
    )

    publisher_counts[
        "classification"
    ] = publisher_counts[
        "publisher_id"
    ].map(
        {
            ON_MARKET_PUBLISHER_ID:
                "ICE Europe Financials - On-Market",
            OFF_MARKET_PUBLISHER_ID:
                "ICE Europe Financials - Off-Market",
        }
    ).fillna("UNKNOWN")

    publisher_counts.to_csv(
        PUBLISHER_REPORT,
        index=False,
    )

    unexpected_publishers = sorted(
        set(data["publisher_id"].unique())
        - {
            ON_MARKET_PUBLISHER_ID,
            OFF_MARKET_PUBLISHER_ID,
        }
    )

    if unexpected_publishers:
        raise ValueError(
            "Unexpected publisher IDs found: "
            f"{unexpected_publishers}"
        )

    off_market_rows = int(
        (
            data["publisher_id"]
            == OFF_MARKET_PUBLISHER_ID
        ).sum()
    )

    print()
    print(
        "Filtering to on-market publisher "
        f"{ON_MARKET_PUBLISHER_ID}..."
    )

    clean = data.loc[
        data["publisher_id"]
        == ON_MARKET_PUBLISHER_ID
    ].copy()

    clean = clean.sort_values(
        [
            "ts_event",
            "instrument_id",
        ]
    ).reset_index(drop=True)

    rows_after = len(clean)

    removed_rows = rows_before - rows_after

    duplicate_key_rows = int(
        clean.duplicated(
            subset=[
                "ts_event",
                "instrument_id",
            ]
        ).sum()
    )

    exact_duplicate_rows = int(
        clean.duplicated().sum()
    )

    invalid_ohlc_rows = int(
        (
            (clean["high"] < clean["low"])
            | (clean["open"] > clean["high"])
            | (clean["open"] < clean["low"])
            | (clean["close"] > clean["high"])
            | (clean["close"] < clean["low"])
        ).sum()
    )

    negative_volume_rows = int(
        (clean["volume"] < 0).sum()
    )

    remaining_publishers = sorted(
        int(value)
        for value in clean[
            "publisher_id"
        ].unique()
    )

    if duplicate_key_rows != 0:
        raise ValueError(
            "Duplicate (ts_event, instrument_id) "
            "rows remain after publisher filtering: "
            f"{duplicate_key_rows}"
        )

    if exact_duplicate_rows != 0:
        raise ValueError(
            "Exact duplicate rows remain: "
            f"{exact_duplicate_rows}"
        )

    if invalid_ohlc_rows != 0:
        raise ValueError(
            "Invalid OHLC rows remain: "
            f"{invalid_ohlc_rows}"
        )

    if negative_volume_rows != 0:
        raise ValueError(
            "Negative volume rows remain: "
            f"{negative_volume_rows}"
        )

    if remaining_publishers != [
        ON_MARKET_PUBLISHER_ID
    ]:
        raise ValueError(
            "Unexpected publishers remain: "
            f"{remaining_publishers}"
        )

    summary = {
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "filter_rule": (
            "publisher_id == 99"
        ),
        "publisher_99_classification": (
            "ICE Europe Financials - On-Market"
        ),
        "publisher_100_classification": (
            "ICE Europe Financials - Off-Market"
        ),
        "rows_before": int(rows_before),
        "off_market_rows_identified": (
            off_market_rows
        ),
        "rows_removed": int(removed_rows),
        "rows_after": int(rows_after),
        "timestamp_start": str(
            clean["ts_event"].min()
        ),
        "timestamp_end": str(
            clean["ts_event"].max()
        ),
        "unique_instrument_ids": int(
            clean["instrument_id"].nunique()
        ),
        "remaining_publishers": (
            remaining_publishers
        ),
        "duplicate_ts_instrument_rows": (
            duplicate_key_rows
        ),
        "exact_duplicate_rows": (
            exact_duplicate_rows
        ),
        "invalid_ohlc_rows": (
            invalid_ohlc_rows
        ),
        "negative_volume_rows": (
            negative_volume_rows
        ),
    }

    print()
    print("Saving canonical Parquet...")

    clean.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    file_hash = sha256_file(
        OUTPUT_FILE
    )

    summary["sha256"] = file_hash

    SUMMARY_FILE.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    HASH_FILE.write_text(
        f"{file_hash}  {OUTPUT_FILE}\n"
    )

    print()
    print("CLEANING COMPLETE")
    print("-----------------")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print(f"Publisher report: {PUBLISHER_REPORT}")
    print(f"Summary         : {SUMMARY_FILE}")
    print(f"SHA-256         : {HASH_FILE}")


if __name__ == "__main__":
    main()
