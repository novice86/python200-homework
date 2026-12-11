import requests
from prefect import get_run_logger, task


# Prefect Question 1
# In Prefect, @flow defines a workflow that orchestrates the execution
# of tasks and other functions. It manages the overall workflow execution,
# state tracking, and dependencies.
#
# @task defines an individual unit of work within a flow. It provides
# features such as automatic retries (when configured), caching,
# execution state tracking, and independent monitoring.
#
# I would not decorate a Celsius-to-Fahrenheit conversion function
# with @task because it is a simple, deterministic, in-memory calculation
# that does not involve I/O, external dependencies, or expensive computation.
# It does not require independent monitoring, retries, or caching.
#
# Adding @task would introduce unnecessary orchestration overhead
# without providing any significant benefits. A regular Python function
# is sufficient in this case.

# Prefect Question 2
@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass

# Prefect Question 3
# In the Prefect UI, I would navigate to Flow Runs, select the
# failed flow run, and locate the failed transform task.
#
# I would open the transform task run and examine its Logs
# and state details to identify the cause of the failure.
#
# I would expect to find:
# - The exception type and error message.
# - The stack trace showing where the error occurred in the code.
# - Log messages generated before the failure.
# - Task execution timestamps and duration.
# - Retry attempts, if retries were configured.

# Production Question 1
# The raise_for_status() method checks the HTTP response status code
# and raises an HTTPError if the response indicates a client error
# (4xx) or a server error (5xx).
#
# It is better than simply checking the status code and printing
# an error message because printing does not stop task execution
# or notify Prefect that the task has failed.
#
# If the API returns a 500 error:
#
# 1. Using raise_for_status():
#    - An exception is raised.
#    - Prefect retries the task if retries are configured.
#    - If the exception remains unhandled after retries, Prefect
#      marks the task as Failed.
#    - Dependent downstream tasks do not execute by default.
#
# 2. Using if response.status_code != 200: print("error"):
#    - An error message is printed, but execution continues.
#    - Prefect may mark the task as Completed if no exception occurs.
#    - Downstream tasks may execute using invalid or incomplete data.
#
# Therefore, raise_for_status() helps prevent invalid data from
# propagating through the pipeline and allows Prefect to properly
# handle failures and retries.

# Production Question 2
# Upsert combines insert and update operations. With on_conflict="date",
# if a record with the same date already exists, it is updated.
# If the date does not exist, a new record is inserted.
#
# When the pipeline crashes during the transform step, the raw data
# has already been successfully loaded into the database.
#
# When the pipeline is re-run from the beginning, upsert prevents
# duplicate records by updating the existing records instead of
# inserting them again.
#
# If plain insert were used instead, the pipeline would encounter
# a unique constraint violation on the date column, causing the
# load_raw task to fail. Without a unique constraint, plain insert
# could create duplicate records.
#
# Upsert helps make the load_raw task idempotent, meaning that
# running it multiple times with the same input produces the same
# database state. This makes the pipeline safer to retry and re-run
# after failures.

# Production Question 3
@task
def load_enriched(enrichment_records: list):
    get_run_logger().info(f"Upserted {len(enrichment_records)} enrichment records.")

# Production Question 4
# The incremental processing check contributes to idempotency by
# identifying records that have already been enriched and processing
# only new or previously unprocessed records.
#
# If the pipeline is re-run with the same input data, previously
# enriched records are skipped instead of being processed again.
#
# Without this check, the pipeline would run the ML and LLM steps
# on all 365 records every time, resulting in:
#
# - Cost: Unnecessary LLM API calls would increase API costs,
#   while repeated ML computations would waste computing resources.
#
# - Time: Reprocessing all records would significantly increase
#   pipeline execution time, even if only one new record was added.
#
# - Data correctness: Although upsert would prevent duplicate records,
#   LLM-generated results may differ between runs. Previously enriched
#   records could be overwritten with different results, even when
#   the input data has not changed.
#
# Incremental processing makes the pipeline more efficient,
# cost-effective, and consistent across repeated executions.
#
# However, if existing raw records are modified, the pipeline
# should detect those changes and reprocess the affected records
# to avoid keeping outdated enrichment results.