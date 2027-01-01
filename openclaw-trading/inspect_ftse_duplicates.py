from pathlib import Path
import json

import databento as db
import pandas as pd


JOB_ID = "IFLL-20260715-YJ9VNRDWH8"

RAW_DIR = Path("data/raw/ftse_batch") / JOB_ID
REPORT_DIR = Path("reports")

SUMMARY_FILE = REPORT_DIR / "ftse_duplicate_summary.json"
SAMPLE_FILE = REPORT_DIR / "ftse_duplicate_sample.csv"
MAPPING_FILE = REPORT_DIR / "ftse_continuous_mappings.csv"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(
        RAW_DIR.glob("*.ohlcv-1m.dbn.zst")
    )

    frames = []
    mappings = []

    print()
    print("FTSE DUPLICATE DIAGNOSTICS")
    print("--------------------------")
    print(f"Monthly files: {len(files)}")
    print()

    for number, path in enumerate(files, start=1):
        print(
            f"[{number:02d}/{len(files):02d}] "
            f"Reading {path.name}"
        )

        store = db.DBNStore.from_file(path)
        df = store.to_df()

        if df.index.name == "ts_event":
            df = df.reset_index()

        df["ts_event"] = pd.to_datetime(
            df["ts_event"],
            utc=True,
        )

        df["source_file"] = path.name

        frames.append(df)

        symbology = store.symbology

        if symbology is not None:
            for continuous_symbol, records in (
                symbology.get("mappings", {}).items()
            ):
                for record in records:
                    mappings.append(
                        {
                            "source_file": path.name,
                            "continuous_symbol": continuous_symbol,
                            "start_date": str(
                                record["start_date"]
                            ),
                            "end_date": str(
                                record["end_date"]
                            ),
                            "mapped_symbol": str(
                                record["symbol"]
                            ),
                        }
                    )

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data = data.sort_values(
        ["ts_event", "instrument_id"]
    ).reset_index(drop=True)

    print()
    print("DBN DATAFRAME COLUMNS")
    print("---------------------")

    for column in data.columns:
        print(column)

    duplicate_mask = data.duplicated(
        subset=["ts_event", "instrument_id"],
        keep=False,
    )

    duplicates = data.loc[
        duplicate_mask
    ].copy()

    groups = duplicates.groupby(
        ["ts_event", "instrument_id"],
        dropna=False,
    )

    group_sizes = groups.size()

    candidate_columns = [
        "publisher_id",
        "rtype",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    differing_columns = {}

    for column in candidate_columns:
        if column not in duplicates.columns:
            continue

        differing_columns[column] = int(
            (
                groups[column].nunique(
                    dropna=False
                ) > 1
            ).sum()
        )

    summary = {
        "total_rows": int(len(data)),
        "duplicate_rows_in_groups": int(
            len(duplicates)
        ),
        "additional_duplicate_rows": int(
            data.duplicated(
                subset=[
                    "ts_event",
                    "instrument_id",
                ]
            ).sum()
        ),
        "duplicate_groups": int(
            len(group_sizes)
        ),
        "max_group_size": (
            int(group_sizes.max())
            if len(group_sizes)
            else 0
        ),
        "groups_size_2": int(
            (group_sizes == 2).sum()
        ),
        "groups_size_gt_2": int(
            (group_sizes > 2).sum()
        ),
        "exact_duplicate_rows": int(
            data.duplicated().sum()
        ),
        "groups_differing_by_column":
            differing_columns,
    }

    print()
    print("DUPLICATE SUMMARY")
    print("-----------------")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("FIRST 40 COLLIDING ROWS")
    print("-----------------------")

    print(
        duplicates.head(40).to_string(
            index=False
        )
    )

    summary_file_text = json.dumps(
        summary,
        indent=2,
    )

    SUMMARY_FILE.write_text(
        summary_file_text
    )

    duplicates.head(1000).to_csv(
        SAMPLE_FILE,
        index=False,
    )

    mapping_df = pd.DataFrame(mappings)

    mapping_df = (
        mapping_df
        .drop_duplicates()
        .sort_values(
            [
                "start_date",
                "end_date",
                "mapped_symbol",
            ]
        )
        .reset_index(drop=True)
    )

    mapping_df.to_csv(
        MAPPING_FILE,
        index=False,
    )

    print()
    print("CONTINUOUS MAPPINGS")
    print("-------------------")

    print(
        mapping_df.to_string(
            index=False
        )
    )

    print()
    print("Reports saved:")
    print(SUMMARY_FILE)
    print(SAMPLE_FILE)
    print(MAPPING_FILE)


if __name__ == "__main__":
    main()
