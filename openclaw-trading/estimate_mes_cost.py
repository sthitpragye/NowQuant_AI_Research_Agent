import os

import databento as db


api_key = os.getenv("DATABENTO_API_KEY")

if not api_key:
    raise RuntimeError("DATABENTO_API_KEY is not set")

client = db.Historical(key=api_key)

cost = client.metadata.get_cost(
    dataset="GLBX.MDP3",
    symbols=["MES.v.0"],
    stype_in="continuous",
    schema="ohlcv-1m",
    start="2022-01-01",
    end="2026-01-01",
)

print()
print("MES DATA REQUEST")
print("----------------")
print("Dataset : GLBX.MDP3")
print("Symbol  : MES.v.0")
print("Schema  : ohlcv-1m")
print("Period  : 2022-01-01 to 2025-12-31")
print()
print(f"Estimated cost: ${cost:.2f}")
