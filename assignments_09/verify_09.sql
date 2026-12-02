-- Query 1: Row count and date range
SELECT COUNT(*) as total_rows, MIN(date) as earliest_date, MAX(date) as latest_date FROM weather_raw;
-- Result:
-- total_rows | earliest_date | latest_date
-- 365        | 2023-01-01    | 2023-12-31

-- Query 2: Missing Values
SELECT COUNT(*)
FROM weather_raw
WHERE precipitation_sum IS NULL
   OR temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR wind_speed_10m_max IS NULL;
-- Result
-- count |
-- 0     |

-- Do your SQL results match your Python results from Step 4? SQL results match the Python results. Total number of rows, 
-- earliest date and latest date are the all the same.
-- Is the row count exactly what you expected for one year of daily data? Is the latest date what you expected? If either one is different, explain why. 
-- Look back at every place in this assignment where you wrote rows to weather_raw. 
-- Returned row count is exactly what I expected for one year of daily data. The latest date is also what I expected. 
-- The row count matches the number of days in a year (365), and the date range covers the entire year from January 1st to December 31st, 
-- which is consistent with the data we inserted into the weather_raw table.
