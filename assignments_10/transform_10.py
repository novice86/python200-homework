import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from supabase import create_client, Client
from prefect import task, flow

from weather_model import WeatherClassifier
from openai import OpenAI


def get_client():
    if load_dotenv(find_dotenv()):
        print("Environment variables loaded from .env file.")

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key:
        raise ValueError("Supabase URL or key not found in environment variables.")

    return create_client(url, key)


def get_openai_client():
    script_dir = Path(__file__).resolve().parent
    env_path = script_dir.parent / ".env"

    if not env_path.exists():
        env_path = script_dir / ".env"

    if load_dotenv(dotenv_path=env_path, override=True):
        print(f"Environment variables loaded from {env_path}")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(f"OPENAI_API_KEY not found in {env_path} or environment.")

    return OpenAI(api_key=api_key)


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

client = get_openai_client()
supabase = get_client()
classifier = WeatherClassifier("models/weather_classifier.pkl")
SYSTEM_PROMPT = (
        "You are writing a one-sentence running recommendation for a daily weather summary app. "
        "You will receive weather conditions for a single day and a machine learning prediction "
        "about whether the day is good for running. "
        "Write exactly one sentence — direct, practical, and specific to the conditions. "
        "Do not use bullet points, headers, or phrases like 'Based on the data'."
)


# Step 1: Incremental Read
@task
def read_new_records():
    raw_rows =  supabase.table("weather_raw").select("*").execute().data
    print(f"Fetched {len(raw_rows)} rows from weather_raw")

    enriched_response = supabase.table("weather_enriched").select("date").execute()
    already_done = {row["date"] for row in enriched_response.data}
    print(f"Found {len(already_done)} already enriched records in weather_enriched")

    to_classify = [row for row in raw_rows if row["date"] not in already_done]
    print(f"Records to classify: {len(to_classify)}")
    return to_classify

# Step 2: ML Transform
@task
def classify(records):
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

# Step 3: LLM Transform
@task
def enrich(enrichment_records, raw_records):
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

# Step 4: Load
@task
def load(enrichment_records):
    db_response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(db_response.data)} rows into 'weather_enriched' table")
    return len(db_response.data)


@flow(name="ETL Pipeline: Weather Data Enrichment", log_prints=True)
def double_transform_flow():
    records = read_new_records()
    if not records:
        print("No new records to process.")
        return

    print(f"Processing {len(records)} new records")
    enrichment_records = classify(records)
    enriched_records = enrich(enrichment_records, records)
    count = load(enriched_records)
    print(f"Loaded {count} records into 'weather_enriched' table")


if __name__ == "__main__":
    double_transform_flow()

    # Step 5: Verify
    print("\nVerification:")
    total_number = supabase.table("weather_enriched").select("*", count="exact", head=True).execute().count
    print(f"Total records in 'weather_enriched': {total_number}")

    sample = supabase.table("weather_enriched").select("*").limit(5).execute()
    for row in sample.data:
        print(f"\n{row['date']} | good={row['good_for_running']} | conf={row['confidence']:.2f}")
        print(f"  LLM Summary: {row['llm_summary']}")

    total_good = supabase.table("weather_enriched").select("*", count="exact", head=True).eq("good_for_running", True).execute().count
    print(f"Total good days predicted: {total_good}")

# LLM summary review:
# - Overall alignment: Most summaries match the good_for_running prediction and
#   confidence tone, though 2023-01-01 and 2023-01-12 output "Recommendation
#   unavailable." and phrasing is fairly repetitive across entries.
# - Strongest summary (2023-01-02): Connects concrete weather features (clear
#   skies, mild temperatures, light winds) to a measured "decent" run
#   recommendation fitting good=True and conf=0.61.
# - Strange/weaker summary (2023-01-13): Gives a specific decimal (12.8°C) and
#   calls conditions "great" despite "moderate wind speeds".
# - Likely causes: Rigid prompt templates/adjective mapping,
#   max_tokens=100 encouraging short formulaic sentences, or prompt/data
#   conditions triggering "Recommendation unavailable."

# Step 8: Reflection
# 1. Cross-city accuracy: If we load weather data for a different city than
#    the one used to train the ML classifier, accuracy will likely drop due to
#    distribution shift, different local climate norms, and varying runner
#    comfort baselines (for example, what feels warm, humid, or windy in one
#    climate may be labeled differently in another).
# 2. LLM vs. classifier authority: In this pipeline, the LLM is purely
#    additive rather than an override—it explains and contextualizes the
#    classifier's prediction and weather features, meaning any error or bias in
#    the ML label propagates into the narrative instead of being corrected.
# 3. Scaling to 50,000 records: Both latency (50,000 sequential network
#    calls) and API cost become major concerns alongside rate limits and
#    partial failure recovery; we would address these with async/concurrent
#    requests or batching, checkpointing/idempotent writes to Supabase, and
#    caching or generating LLM summaries only for filtered/key subsets.

# Link to the video walkthrough: https://youtu.be/S6uRoCFmADA