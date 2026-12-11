SELECT
    CASE
        WHEN tenure_months < 7 THEN '01-06 months'
        WHEN tenure_months < 13 THEN '07-12 months'
        WHEN tenure_months < 25 THEN '13-24 months'
        ELSE '25+ months'
    END AS tenure_cohort,
    count(*) AS customers,
    avg(converted) AS conversion_rate,
    avg(average_order_value) AS average_order_value,
    avg(discount_affinity) AS discount_affinity
FROM customers
GROUP BY tenure_cohort
ORDER BY min(tenure_months);
