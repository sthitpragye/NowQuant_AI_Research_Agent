import os

import databento as db


DATASET = "IFLL.IMPACT"


def main():
    api_key = os.getenv("DATABENTO_API_KEY")

    if not api_key:
        raise RuntimeError(
            "DATABENTO_API_KEY is not set"
        )

    client = db.Historical(key=api_key)

    publishers = client.metadata.list_publishers()

    print()
    print("FTSE PUBLISHER DIAGNOSTICS")
    print("--------------------------")
    print(f"Dataset: {DATASET}")
    print()

    matches = []

    for publisher in publishers:
        text = str(publisher)

        if (
            DATASET in text
            or "'publisher_id': 99" in text
            or "'publisher_id': 100" in text
            or '"publisher_id": 99' in text
            or '"publisher_id": 100' in text
        ):
            matches.append(publisher)

    for publisher in matches:
        print(publisher)


if __name__ == "__main__":
    main()
