SELECT
    date_trunc('month', week_start) AS month,
    round(sum(search_spend), 2) AS search_spend,
    round(sum(social_spend), 2) AS social_spend,
    round(sum(video_spend), 2) AS video_spend,
    round(sum(sales), 2) AS sales,
    count(*) AS weeks
FROM weekly_marketing
GROUP BY month
ORDER BY month;
