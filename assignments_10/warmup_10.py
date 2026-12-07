import time
# ML/LLM Question 1
# The ML step produced a binary label and a confidence score for each day. 
# That is useful data, but it is not something you could hand to a user directly — a boolean 
# and a probability don't tell a runner what to expect or why. 
# This is where the LLM step earns its place: it takes the weather features and 
# the model's prediction and produces a short, human-readable recommendation.
# if we try to swap them - using LLM to make hte binary good/skip prediction and 
# and the ML model to write the recommendation, we would lose the ability to make 
# a prediction based on historical data and patterns, which is what the ML model is designed for. 
# The LLM is better suited for generating human-readable text based on the prediction and weather features, 
# while the ML model is better suited for making predictions based on historical data.

# ML/LLM Question 2
# For each task below, write one sentence in a comment block stating whether you would use a trained ML model, an LLM, or deterministic code, and why:

# Converting a date string like "2023-07-04" to day-of-week - Deterministic code - there's a clear, rule-based way to convert dates to days of the week
# Classifying a job posting as "entry-level", "mid-level", or "senior" based on freeform text - LLM - requires understanding and interpreting natural language
# Predicting customer churn given 15 numeric features and a labeled training dataset - ML model - uses historical data to make predictions
# Normalizing inconsistent city names ("NYC", "New York City", "New York, NY") to a canonical form - Deterministic code - there's a clear, rule-based way to standardize city names
# Summing a column of revenue figures - Deterministic code - straightforward arithmetic operation

# ML/LLM Question 3
# In a comment block, answer: what is incremental processing, and why is it important for this pipeline? 
# What would happen — in terms of cost and data correctness — if the transform script re-processed all 365 records every time it ran?
# Incremental processing is the practice of processing only new or changed data since the last run, 
# rather than re-processing all data. It is important for this pipeline to reduce computational costs and avoid unnecessary processing.
# If the transform script re-processed all 365 records every time it ran, it would lead to increased costs due to redundant computations 
# and could potentially introduce data correctness issues, such as duplicate records.

# Prompt Question 1
# "You are writing a two-sentence running recommendation for a daily weather summary app, "
# "where the first sentence states the prediction and the second sentence explains the reasoning."
# "You will receive weather conditions for a single day and a machine learning prediction "
# "about whether the day is good for running. "
# "Write exactly two sentences — direct, practical, and specific to the conditions. "
# "Do not use bullet points, headers, or phrases like 'Based on the data'."
# Validation logic should check len(sentences) > 3 instead of len(sentences) > 2, because the model now
# generate 2 senences instead of 1.

# Prompt Question 2
# Write a function call_with_retry(client, messages, max_retries=3) that calls client.chat.completions.create() 
# and retries up to max_retries times on any exception, with a 2-second wait between attempts. 
# On final failure, return None. In a comment, describe when you would use this in a production pipeline.
# We would use this function in a production pipeline when making an API call to an external service
# that may occasionally fail due to network issues, rate limiting, or other transient errors.

def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=200,
            )
            return response
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
    return None