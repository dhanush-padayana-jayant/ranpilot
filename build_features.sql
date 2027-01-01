-- Feature and target build for hourly cell KPIs (DuckDB).
-- Every feature at time t uses only rows at or before t.
-- Targets use LEAD() and are kept in separate columns (y_1h, y_24h).
WITH base AS (
    SELECT cell_id, cell_type, ts, prb_util, dl_throughput_mbps, active_users, is_anomaly
    FROM kpis
),
lagged AS (
    SELECT *,
        LAG(prb_util, 1)   OVER w AS prb_lag_1h,
        LAG(prb_util, 24)  OVER w AS prb_lag_24h,
        LAG(prb_util, 168) OVER w AS prb_lag_168h,
        AVG(prb_util)          OVER (PARTITION BY cell_id ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) AS prb_mean_24h,
        STDDEV_SAMP(prb_util)  OVER (PARTITION BY cell_id ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) AS prb_std_24h,
        AVG(prb_util)          OVER (PARTITION BY cell_id ORDER BY ts ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) AS prb_mean_168h,
        AVG(prb_util)          OVER (PARTITION BY cell_id ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS prb_mean_to_date,
        STDDEV_SAMP(prb_util)  OVER (PARTITION BY cell_id ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS prb_std_to_date,
        LEAD(prb_util, 1)  OVER w AS y_1h,
        LEAD(prb_util, 24) OVER w AS y_24h
    FROM base
    WINDOW w AS (PARTITION BY cell_id ORDER BY ts)
)
SELECT
    cell_id, cell_type, ts, prb_util, dl_throughput_mbps, active_users, is_anomaly,
    prb_lag_1h, prb_lag_24h, prb_lag_168h,
    prb_mean_24h, COALESCE(prb_std_24h, 0) AS prb_std_24h, prb_mean_168h,
    -- per-cell z-score against history up to now only (no future data)
    CASE WHEN prb_std_to_date IS NULL OR prb_std_to_date < 1e-6 THEN 0
         ELSE (prb_util - prb_mean_to_date) / prb_std_to_date END AS prb_z_to_date,
    dl_throughput_mbps / NULLIF(active_users, 0) AS tput_per_user,
    SIN(2 * PI() * EXTRACT(hour FROM ts) / 24.0) AS hour_sin,
    COS(2 * PI() * EXTRACT(hour FROM ts) / 24.0) AS hour_cos,
    EXTRACT(isodow FROM ts) AS dow,
    CASE WHEN EXTRACT(isodow FROM ts) >= 6 THEN 1 ELSE 0 END AS is_weekend,
    y_1h, y_24h
FROM lagged
-- the first 168 hours of each cell lack a full weekly lag; drop them
WHERE prb_lag_168h IS NOT NULL
ORDER BY cell_id, ts;
