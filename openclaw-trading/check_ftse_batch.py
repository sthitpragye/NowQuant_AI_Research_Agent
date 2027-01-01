import json
import os
from pathlib import Path

import databento as db


JOB_FILE = Path("data/raw/ftse_batch_job.json")


def main():
    api_key = os.getenv("DATABENTO_API_KEY")

    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY is not set")

    if not JOB_FILE.exists():
        raise FileNotFoundError(
            f"{JOB_FILE} does not exist."
        )

    job = json.loads(JOB_FILE.read_text())
    job_id = job["id"]

    client = db.Historical(key=api_key)

    details = client.batch.get_job_details(
        job_id=job_id,
    )

    print()
    print("FTSE 100 BATCH JOB STATUS")
    print("-------------------------")
    print(f"Job ID : {job_id}")
    print(f"State  : {details.get('state')}")
    print()

    print("FULL JOB DETAILS")
    print("----------------")
    print(json.dumps(details, indent=2, default=str))


if __name__ == "__main__":
    main()
