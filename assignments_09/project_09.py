import requests
import json
import os

import pandas as pd

from dotenv import load_dotenv, find_dotenv
from supabase import create_client, Client


# Step 1: Extract
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 35.7272,
    "longitude": -78.8541,
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    ],
    "timezone": "America/New_York",
}
response = requests.get(url, params=params)
response.raise_for_status()
print(f"Status: {response.status_code}")

data = response.json()
daily = data["daily"]
print(f"Variables: {list(daily.keys())}")

# Step 2: Transform
raw_cols = list(daily.keys())
num_rows = len(daily[raw_cols[0]]) if raw_cols else 0
key_map = {"time": "date"}


# Defensive check: ensure every column has the same length before zipping
for col in raw_cols:
    if len(daily[col]) != num_rows:
        raise ValueError(
            f"Column length mismatch: '{col}' has {len(daily[col])} rows, "
            f"expected {num_rows}"
        )

mapped_cols = [(raw_col, key_map.get(raw_col, raw_col)) for raw_col in raw_cols]
records = [
    {target_col: daily[raw_col][i] for raw_col, target_col in mapped_cols}
    for i in range(num_rows)
]

# For the whole year I expect to have 365 years, this is the exact number of days in 2023, which is not a leap year.
if records:
    print("First record:", records[0])
    print("Last record:", records[-1])
else:
    print("No records returned.")


# Step 3: Load
def get_client():
    if load_dotenv(find_dotenv()):
        print("Environment variables loaded from .env file.")

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key:
        raise ValueError("Supabase URL or key not found in environment variables.")

    return create_client(url, key)

def safe_upsert(client: Client, records: list[dict]) -> None:
    response = (
        client.table("weather_raw")
        .upsert(records, on_conflict="date")  # Use the primary key column name for on_conflict
        .execute()
    )
    print(f"Upserted {len(response.data)} records")

supabase_client = get_client()
safe_upsert(client=supabase_client, records=records)

# Idempotency check: rerun the upsert again to ensure no duplicates are created
safe_upsert(client=supabase_client, records=records)

# Check the number of records in the table after the upsert operation. It should be 365 for the year 2023.
response = supabase_client.table("weather_raw").select("*").execute()
print(f"Total number of records: {len(response.data)}. Expected 365 records for the year 2023.")
# Idempotency is when we can run the same operation multiple times and still have stable and valid results. 
# In this case, running the upsert operation multiple times should not create duplicate records in the database.


# Step 4: Verify
response = supabase_client.table("weather_raw").select("*").execute()
print(f"Total number of records: {len(response.data)}")

column = "date"
earliest_res = (
    supabase_client.table("weather_raw")
    .select(column)
    .order(column, desc=False)
    .limit(1)
    .execute()
)
latest_res = (
    supabase_client.table("weather_raw")
    .select(column)
    .order(column, desc=True)
    .limit(1)
    .execute()
)
earliest = earliest_res.data[0][column] if earliest_res.data else None
latest = latest_res.data[0][column] if latest_res.data else None
print(f"Earliest {column}: {earliest} | Latest {column}: {latest}")

response = supabase_client.table("weather_raw").select("*").eq("date", "2023-07-04").execute()
print(response.data)

# Link to the video: https://youtu.be/_VExzf1FHhM

