SELECT COUNT(*), MAX(loaded_at) FROM weather_raw;
-- Results  | latest_loaded_at
-- 365      | 2026-12-01 00:01:10.27799+00

SELECT 
    COUNT(*), 
    MAX(enriched_at) AS latest_enriched_at,
    ROUND (
        (SELECT COUNT(*)
            FROM weather_enriched
            WHERE good_for_running IS TRUE) * 100.0 / COUNT(*),
        1
    ) AS good_for_running_pct

FROM weather_enriched;
-- count | latest_enriched_at | good_for_running_pct
-- 365   | 2026-12-10 16:11:20.487585+00 | 41.4

-- The latest_enriched_at and latest_loaded_at timestamps are from
-- different pipeline runs. For testing purposes, I removed 200 rows
-- from the weather_enriched table to verify that incremental
-- processing works correctly. The pipeline successfully identified
-- records that had not yet been enriched, performed both transformation
-- steps (ML and LLM), and loaded the results into the weather_enriched table.
--
-- The percentage of days suitable for running (41.4%) seems plausible
-- given the climate in Apex, North Carolina. Summers are typically hot
-- and humid, while spring and fall can also have unusually warm days.
-- Periods of rain and cold winter days further reduce the number of
-- suitable running days. Therefore, having slightly less than half
-- of the year suitable for running seems realistic.