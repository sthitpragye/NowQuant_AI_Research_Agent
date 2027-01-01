import json
import os
from pathlib import Path

import databento as db


DATASET = "IFLL.IMPACT"
SYMBOL = "Z.v.0"
STYPE_IN = "continuous"
SCHEMA = "ohlcv-1m"
START = "2023-01-01"
END = "2026-07-01"

JOB_FILE = Path("data/raw/ftse_batch_job.json")


def main():
    api_key = os.getenv("DATABENTO_API_KEY")

    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY is not set")

    JOB_FILE.parent.mkdir(parents=True, exist_ok=True)

    if JOB_FILE.exists():
        raise FileExistsError(
            f"{JOB_FILE} already exists.\n"
            "Refusing to submit another potentially billable batch job.\n"
            "Inspect the existing job file instead."
        )

    print()
    print("FTSE 100 FUTURES BATCH REQUEST")
    print("------------------------------")
    print(f"Dataset : {DATASET}")
    print(f"Symbol  : {SYMBOL}")
    print(f"stype   : {STYPE_IN}")
    print(f"Schema  : {SCHEMA}")
    print(f"Start   : {START}")
    print(f"End     : {END}")
    print()
    print("Submitting ONE batch job to Databento...")

    client = db.Historical(key=api_key)

    job = client.batch.submit_job(
        dataset=DATASET,
        symbols=[SYMBOL],
        stype_in=STYPE_IN,
        schema=SCHEMA,
        start=START,
        end=END,
        encoding="dbn",
        compression="zstd",
        split_duration="month",
    )

    job_id = job["id"]

    JOB_FILE.write_text(
        json.dumps(job, indent=2, default=str)
    )

    print()
    print("BATCH JOB SUBMITTED")
    print("-------------------")
    print(f"Job ID   : {job_id}")
    print(f"Job file : {JOB_FILE}")
    print()
    print("IMPORTANT:")
    print("Do not run this submission script again.")
    print("The batch job is now being prepared by Databento.")


if __name__ == "__main__":
    main()
