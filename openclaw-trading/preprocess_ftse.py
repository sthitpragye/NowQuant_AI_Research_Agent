from pathlib import Path
import hashlib
import json

import databento as db
import numpy as np
import pandas as pd


JOB_ID = "IFLL-20260715-YJ9VNRDWH8"

RAW_DIR = Path("data/raw/ftse_batch") / JOB_ID
PROCESSED_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

OUTPUT_FILE = PROCESSED_DIR / "ftse_100_1m.parquet"
MONTHLY_REPORT_FILE = REPORT_DIR / "ftse_monthly_validation.csv"
ROLL_REPORT_FILE = REPORT_DIR / "ftse_roll_transitions.csv"
SUMMARY_FILE = REPORT_DIR / "ftse_validation_summary.json"
HASH_FILE = REPORT_DIR / "ftse_100_1m_sha256.txt"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_month(path):
    store = db.DBNStore.from_file(path)

    df = store.to_df()

    if df.index.name == "ts_event":
        df = df.reset_index()

    if "ts_event" not in df.columns:
        raise ValueError(
            f"{path.name}: ts_event was not found after DBN conversion"
        )

    df["ts_event"] = pd.to_datetime(
        df["ts_event"],
        utc=True,
    )

    return store, df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob("*.ohlcv-1m.dbn.zst"))

    if not files:
        raise FileNotFoundError(
            f"No DBN.ZST files found under {RAW_DIR}"
        )

    print()
    print("FTSE 100 DATA VALIDATION")
    print("------------------------")
    print(f"Raw directory : {RAW_DIR}")
    print(f"Monthly files : {len(files)}")
    print()

    frames = []
    monthly_rows = []
    symbology_records = []

    for number, path in enumerate(files, start=1):
        print(
            f"[{number:02d}/{len(files):02d}] "
            f"Reading {path.name}"
        )

        store, df = load_month(path)

        if len(df) == 0:
            raise ValueError(
                f"{path.name}: file contains zero records"
            )

        required_columns = {
            "ts_event",
            "instrument_id",
            "open",
            "high",
            "low",
            "close",
            "volume",
        }

        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"{path.name}: missing columns "
                f"{sorted(missing_columns)}"
            )

        duplicate_rows = int(
            df.duplicated(
                subset=["ts_event", "instrument_id"]
            ).sum()
        )

        null_rows = {
            column: int(df[column].isna().sum())
            for column in [
                "open",
                "high",
                "low",
                "close",
                "volume",
            ]
        }

        invalid_ohlc = int(
            (
                (df["high"] < df["low"])
                | (df["high"] < df["open"])
                | (df["high"] < df["close"])
                | (df["low"] > df["open"])
                | (df["low"] > df["close"])
            ).sum()
        )

        negative_volume = int(
            (df["volume"] < 0).sum()
        )

        monthly_rows.append(
            {
                "file": path.name,
                "rows": int(len(df)),
                "start": df["ts_event"].min(),
                "end": df["ts_event"].max(),
                "instrument_ids": int(
                    df["instrument_id"].nunique()
                ),
                "duplicate_ts_instrument": duplicate_rows,
                "invalid_ohlc": invalid_ohlc,
                "negative_volume": negative_volume,
                "null_open": null_rows["open"],
                "null_high": null_rows["high"],
                "null_low": null_rows["low"],
                "null_close": null_rows["close"],
                "null_volume": null_rows["volume"],
            }
        )

        symbology_records.append(
            {
                "file": path.name,
                "symbology": str(store.symbology),
            }
        )

        frames.append(df)

    print()
    print("Combining monthly files...")

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data = data.sort_values(
        ["ts_event", "instrument_id"]
    ).reset_index(drop=True)

    duplicate_rows = int(
        data.duplicated(
            subset=["ts_event", "instrument_id"]
        ).sum()
    )

    if duplicate_rows:
        print(
            f"WARNING: {duplicate_rows:,} duplicate "
            "timestamp/instrument rows found."
        )

    exact_duplicates = int(
        data.duplicated().sum()
    )

    # Identify changes in the continuous contract's mapped instrument.
    instrument_change = (
        data["instrument_id"]
        != data["instrument_id"].shift(1)
    )

    roll_positions = np.flatnonzero(
        instrument_change.to_numpy()
    )

    roll_rows = []

    for position in roll_positions:
        if position == 0:
            continue

        previous_row = data.iloc[position - 1]
        current_row = data.iloc[position]

        previous_close = float(previous_row["close"])
        current_open = float(current_row["open"])

        roll_rows.append(
            {
                "previous_ts": previous_row["ts_event"],
                "current_ts": current_row["ts_event"],
                "previous_instrument_id": int(
                    previous_row["instrument_id"]
                ),
                "current_instrument_id": int(
                    current_row["instrument_id"]
                ),
                "previous_close": previous_close,
                "current_open": current_open,
                "raw_price_gap": (
                    current_open - previous_close
                ),
                "raw_gap_pct": (
                    (
                        current_open / previous_close
                    ) - 1.0
                    if previous_close != 0
                    else np.nan
                ),
            }
        )

    roll_df = pd.DataFrame(roll_rows)

    monthly_df = pd.DataFrame(monthly_rows)

    print("Calculating timestamp diagnostics...")

    data["time_diff_seconds"] = (
        data["ts_event"]
        .diff()
        .dt.total_seconds()
    )

    positive_gaps = data.loc[
        data["time_diff_seconds"] > 60,
        "time_diff_seconds",
    ]

    summary = {
        "job_id": JOB_ID,
        "monthly_file_count": len(files),
        "total_rows": int(len(data)),
        "timestamp_start": str(data["ts_event"].min()),
        "timestamp_end": str(data["ts_event"].max()),
        "unique_instrument_ids": int(
            data["instrument_id"].nunique()
        ),
        "instrument_id_changes": int(len(roll_df)),
        "duplicate_ts_instrument_rows": duplicate_rows,
        "exact_duplicate_rows": exact_duplicates,
        "invalid_ohlc_rows": int(
            (
                (data["high"] < data["low"])
                | (data["high"] < data["open"])
                | (data["high"] < data["close"])
                | (data["low"] > data["open"])
                | (data["low"] > data["close"])
            ).sum()
        ),
        "negative_volume_rows": int(
            (data["volume"] < 0).sum()
        ),
        "gaps_over_60_seconds": int(
            len(positive_gaps)
        ),
        "largest_timestamp_gap_seconds": (
            float(positive_gaps.max())
            if len(positive_gaps)
            else 0.0
        ),
    }

    # time_diff_seconds is diagnostic only and must not become
    # a strategy feature.
    data = data.drop(columns=["time_diff_seconds"])

    print("Saving processed Parquet...")

    data.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    monthly_df.to_csv(
        MONTHLY_REPORT_FILE,
        index=False,
    )

    roll_df.to_csv(
        ROLL_REPORT_FILE,
        index=False,
    )

    SUMMARY_FILE.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    output_hash = sha256_file(OUTPUT_FILE)

    HASH_FILE.write_text(
        f"{output_hash}  {OUTPUT_FILE}\n"
    )

    print()
    print("VALIDATION COMPLETE")
    print("-------------------")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print(f"Processed data : {OUTPUT_FILE}")
    print(f"Monthly report : {MONTHLY_REPORT_FILE}")
    print(f"Roll report    : {ROLL_REPORT_FILE}")
    print(f"Summary        : {SUMMARY_FILE}")
    print(f"SHA-256        : {output_hash}")

    print()
    print("FIRST SYMBOLOGY RECORD")
    print("----------------------")
    print(symbology_records[0]["symbology"])


if __name__ == "__main__":
    main()
