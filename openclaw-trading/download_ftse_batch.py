import json
import os
from pathlib import Path

import databento as db


JOB_FILE = Path("data/raw/ftse_batch_job.json")
OUTPUT_DIR = Path("data/raw/ftse_batch")


def main():
    api_key = os.getenv("DATABENTO_API_KEY")

    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY is not set")

    if not JOB_FILE.exists():
        raise FileNotFoundError(
            f"{JOB_FILE} does not exist. "
            "The batch job record is required."
        )

    job = json.loads(JOB_FILE.read_text())
    job_id = job["id"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client = db.Historical(key=api_key)

    print()
    print("FTSE 100 BATCH DOWNLOAD")
    print("-----------------------")
    print(f"Job ID     : {job_id}")
    print(f"Output dir : {OUTPUT_DIR}")
    print()
    print("Downloading prepared batch files...")

    downloaded_files = client.batch.download(
        job_id=job_id,
        output_dir=OUTPUT_DIR,
    )

    print()
    print("DOWNLOAD COMPLETE")
    print("-----------------")

    for path in downloaded_files:
        print(path)

    print()
    print(f"Downloaded {len(downloaded_files)} files.")


if __name__ == "__main__":
    main()
