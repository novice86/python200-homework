import os
from dotenv import load_dotenv, find_dotenv
from supabase import create_client, Client
from datetime import date, timedelta


# Connection Question 1
# Supabase uses two pieces of information to identify and authenticate a client:
# Project URL — a unique URL for your project, in the form https://<project-id>.supabase.co.
# This is the address your Python script talks to.
# API key (anon key) — a long string that identifies your application. 
# Supabase exposes two keys: the anon (public) key and the service_role (secret) key. For this course you will use the anon key,
# which has read and write access to tables by default when Row Level Security is disabled.
# To find them: in the project dashboard, click the gear icon (Project Settings) in the left sidebar, then API. 
# You will see both keys listed under "Project API keys" and the URL under "Project URL".
# API keys must never appear in source code otherwise it can be scraped by automated bots.

# Connection Question 2
def get_client():
    if load_dotenv(find_dotenv()):
        print("Environment variables loaded from .env file.")

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key:
        raise ValueError("Supabase URL or key not found in environment variables.")

    return create_client(url, key)


# Connection Question 3
# Supabase enables Row Level Security (RLS) on new tables by default. 
# RLS lets to  define fine-grained access policies — for example, "a user can only read their own rows."
# It is an important production feature, but it adds complexity during development. 
# For this course, we will disable RLS on supabase tables after creating them. 
# In real applications it should be enabled and policies should be defined to allow access to the data that we need.

# CRUD Question 1
# if we run this function twice insert will raise an error since a row with primary key already exists.
# To avoid this, we can use upsert instead of insert. Upsert will insert a new row if the primary key does not exist,
# or update the existing row if it does.
def insert_test_record(supabase: Client) -> None:
    weather_data = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 25.0,
        "temperature_2m_min": 15.0,
        "precipitation_sum": 1.0,
        "wind_speed_10m_max": 5.0,
    }

    return supabase.table("weather_raw").insert(weather_data).execute()


client = get_client()
insert_test_record(client)

# CRUD Question 2
def get_records_by_date_range(supabase: Client, start_date: str, end_date: str) -> list[dict]:
    response = supabase.table("weather_raw").select("*").gte("date", start_date).lte("date", end_date).execute()
    return response.data

today = date.today()
start_date = (today - timedelta(days=1)).isoformat()
end_date = (today + timedelta(days=1)).isoformat()
print(get_records_by_date_range(client, start_date, end_date))

# CRUD Question 3
# Plain insert raises an error if a row with the same primary key already exists.
# Upsert insert a new row if the key is new and updates the existing row if it is not.
# When to choose each:
#   - Choose insert for a first-time / append-only load, where a
#     duplicate should be a loud error, not silently merged. Example:
#     loading a brand-new batch of weather days that have never been
#     loaded before, or an append-only event log where every event is
#     a distinct record and a repeat would mean a bug upstream.
#   - Choose upsert for a repeatable pipeline load, where the same
#     job may run again or data may arrive late / corrected. Example:
#     the daily weather pipeline re-running for 2026-11-30 after a
#     retry, or a corrected temperature for 2026-11-30 arriving the
#     next day: upsert updates that one day's row instead of adding
#     a second 2026-11-30 row and double-counting the day downstream.

def safe_upsert(supabase: Client, records: list[dict]) -> None:
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")  # Use the primary key column name for on_conflict
        .execute()
    )
    print(f"Upserted {len(response.data)} records")


# Idempotency Question 1
# Data pipeline  tend to routinely fail mid-run due to netwwork timeouts, rate limits, expired credentials.
# An idempotent pipeline make retries safe by ensuring re-running a batch or job leaves the target dataset
# in the exact same valid state wiothout creating duplicates, dropping records.

#concrete failure example (crash halfway through + restart):
# Suppose a daily ingestion script reads 10,000 transaction rows for `2026-11-29`
# and appends them directly to `transactions_raw` using `INSERT INTO ...`
# without deduplicatio. After inserting 6,200 rows,
# the script crashes due to a transient database connection drop. When the job
# restarts from the beginning for `2026-11-29`, it re-inserts all 10,000 rows,
# leaving 16,200 rows in the table—6,200 transactions are duplicated, inflating
# revenue sums, transaction counts, and downstream reporting metrics.
    