-- Dates with no enrichment. Write one query that returns every date in weather_raw 
-- that has no matching row in weather_enriched. Use a LEFT JOIN on date and WHERE ... IS NULL. 
-- Sort the results by date.

-- Dates with no enrichment query:
SELECT wr.date
FROM weather_raw as wr
LEFT JOIN weather_enriched as we ON wr.date = we.date
WHERE we.date IS NULL
ORDER BY wr.date;
-- for the first run it returns 365 records, for the second run it returns 0 records, because all dates have been enriched.

-- Good vs not good query:
SELECT good_for_running, COUNT(*) as total_days
FROM weather_enriched
GROUP BY good_for_running;

-- Good vs Bad days response:
-- good_for_running | total_days
-- false            | 214
-- true             | 151


-- Due to incremental processing, the first run of the ETL pipeline will return 365 records for dates with no enrichment, 
-- while subsequent runs will return 0 records as all dates have been enriched. 
-- The good vs not good query shows that there are 214 days not good for running and 151 days that are good for running in the weather_enriched table.
-- These results match the good-day count of the Python script, confirming that the ETL pipeline is functioning correctly and enriching the data as expected.