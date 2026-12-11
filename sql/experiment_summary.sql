SELECT
    variant,
    count(*) AS assigned_users,
    sum(converted) AS conversions,
    avg(converted) AS conversion_rate,
    avg(baseline_segment) AS baseline_segment_share
FROM experiment
GROUP BY variant
ORDER BY variant;
