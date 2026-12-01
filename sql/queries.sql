
-- Q1. Successful recharge revenue by plan
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(r.recharge_id) AS successful_recharges,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr
FROM recharges r
JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2. Subscribers who have never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3. Rank subscribers by tenure within each city
SELECT
    subscriber_id,
    city,
    tenure_months,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY tenure_months DESC, subscriber_id
    ) AS row_num,
    RANK() OVER (
        PARTITION BY city
        ORDER BY tenure_months DESC
    ) AS tenure_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY tenure_months DESC
    ) AS dense_tenure_rank
FROM subscribers
ORDER BY city, tenure_rank, subscriber_id;


-- Q4. Running total of successful recharges for TP00010
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
