import requests
import os

from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from functools import lru_cache

from prefect import get_run_logger, task, flow
from supabase import create_client, Client

from weather_model import WeatherClassifier
from openai import OpenAI


@lru_cache(maxsize=1)
def load_environment():
    if load_dotenv(find_dotenv()):
        print("Environment variables loaded from .env file.")


def get_supabase_client():
    load_environment()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key:
        raise ValueError("Supabase URL or key not found in environment variables.")

    return create_client(url, key)


def get_openai_client():
    load_environment()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables.")

    return OpenAI(api_key=api_key)


def read_new_records() -> list[dict]:
    """Reads new records from the weather_raw table that have not yet been enriched.
    Returns:
        list[dict]: A list of new records to be enriched.
    """
    supabase = get_supabase_client()
    raw_rows =  supabase.table("weather_raw").select("*").execute().data
    print(f"Fetched {len(raw_rows)} rows from weather_raw")

    enriched_response = supabase.table("weather_enriched").select("date").execute()
    already_done = {row["date"] for row in enriched_response.data}
    print(f"Found {len(already_done)} already enriched records in weather_enriched")

    to_classify = [row for row in raw_rows if row["date"] not in already_done]
    print(f"Records to classify: {len(to_classify)}")
    return to_classify


def classify(records: list[dict]) -> list[dict]:
    """Classifies weather records using the provided classifier.
    Args:
        records (list[dict]): A list of raw records to classify.
    Returns:
        list[dict]: A list of classified records with additional fields."""

    classifier = WeatherClassifier("models/weather_classifier.pkl")
    predictions = classifier.predict(records)

    good = sum(1 for p in predictions if p.label == "good")
    print(f"Good days predicted: {good} / {len(predictions)}")
    confidences = [p.probability for p in predictions]
    print(f"Confidence range: {min(confidences):.2f} - {max(confidences):.2f}")

    classified_records = []
    for row, prediction in zip(records, predictions):
        classified_records.append(
            {
                "date": row["date"],
                "good_for_running": prediction.label == "good",
                "confidence": round(prediction.probability, 4),
                "llm_summary": None,  # Placeholder for LLM summary
            }
        )
    return classified_records


def validate_summary(text):
    text = text.strip()
    if not text:
        return None
    
    sentences = [s for s in text.split(".") if s.strip()]
    if len(sentences) > 2:
        return None
    return text


def make_user_message(row, good_for_running, confidence):
    prediction_text = "good for running" if good_for_running else "not ideal for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C, Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text} (confidence: {confidence:.0%})"
    )


def enrich(enrichment_records, raw_records):
    SYSTEM_PROMPT = (
        "You are writing a one-sentence running recommendation for a daily weather summary app. "
        "You will receive weather conditions for a single day and a machine learning prediction "
        "about whether the day is good for running. "
        "Write exactly one sentence — direct, practical, and specific to the conditions. "
        "Do not use bullet points, headers, or phrases like 'Based on the data'."
    )
    client = get_openai_client()
    by_date = {row["date"]: row for row in raw_records}
    for i, record in enumerate(enrichment_records):
        raw_row = by_date.get(record["date"])

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_message(
                        raw_row, record["good_for_running"], record["confidence"]
                    )},
                ],
                max_tokens=100,
            )
            raw_summary = response.choices[0].message.content
            summary = validate_summary(raw_summary) or "Recommendation unavailable."
        except Exception as e:
            print(f"  API error on {record['date']}: {e}")
            summary = "Recommendation unavailable."

        record["llm_summary"] = summary

        if (i + 1) % 50 == 0:
            print(f"Enriched {i + 1} / {len(enrichment_records)} records")

    return enrichment_records


@task(retries=2, retry_delay_seconds=10)
def extract(url: str, params: dict) -> list[dict]:
    """Extracts weather data from the API and returns a list of records.
    Args:
        url (str): The API endpoint URL.
        params (dict): Query parameters for the API request.
    Returns:
        list[dict]: A list of records, each represented as a dictionary.
    Raises:
        requests.exceptions.RequestException: If the API request fails.
        ValueError: If there is a mismatch in column lengths.
    """

    logger = get_run_logger()
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        logger.info(f"Status: {response.status_code}")
        
        data = response.json()
        daily = data["daily"]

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
        logger.info(f"Extracted {len(records)} records from API.")
        return records
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
        raise


@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list[dict]) -> None:
    """Loads raw weather data into the database.
    Args:
        records (list[dict]): A list of records to load.
    """
    logger = get_run_logger()
    client = get_supabase_client()
    response = (
        client.table("weather_raw")
        .upsert(records, on_conflict="date")  # Use the primary key column name for on_conflict
        .execute()
    )
    logger.info(f"Upserted {len(response.data)} records into 'weather_raw' table.")


@task
def transform() -> list[dict]:
    """Transforms raw weather data into enriched records.
    Returns:
        list[dict]: A list of enriched records.
    """
    logger = get_run_logger()
    to_classify = read_new_records()
    if not to_classify:
        logger.info("No new records to process.")
        return []
    
    enrichment_records = classify(to_classify)
    enrichment_records = enrich(enrichment_records, to_classify)

    return enrichment_records


@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list[dict]) -> None:
    """Loads enriched weather data into the database.
    Args:
        enrichment_records (list[dict]): A list of enriched records to load.
    """
    logger = get_run_logger()
    if not enrichment_records:
        logger.info("No enriched records to load.")
        return

    client = get_supabase_client()
    response = (
        client.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    logger.info(f"Upserted {len(response.data)} records into 'weather_enriched' table.")


@flow(name="ETL Pipeline: Weather Data Enrichment", log_prints=True, retries=2, retry_delay_seconds=5)
def flow():
    """Main ETL flow for weather data enrichment."""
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
    logger = get_run_logger()

    records = extract(url, params)
    load_raw(records)
    enrichment_records = transform()
    load_enriched(enrichment_records)
    logger.info("Pipeline is completed")


if __name__ == "__main__":
    flow()

# link to the video walkthrough: https://youtu.be/dw5WQOvTW_o