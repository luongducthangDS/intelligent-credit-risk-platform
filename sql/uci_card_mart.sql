WITH monthly AS (
    SELECT
        r.ID AS application_id,
        m.month_back,
        greatest(m.delay, 0) AS delay,
        greatest(m.bill, 0) AS balance,
        m.paid
    FROM uci_source r
    CROSS JOIN LATERAL (VALUES
        (1, r.X6, r.X12, r.X18),
        (2, r.X7, r.X13, r.X19),
        (3, r.X8, r.X14, r.X20),
        (4, r.X9, r.X15, r.X21),
        (5, r.X10, r.X16, r.X22),
        (6, r.X11, r.X17, r.X23)
    ) AS m(month_back, delay, bill, paid)
),
history AS (
    SELECT
        application_id,
        count(*) AS history_months,
        max(balance) FILTER (month_back = 1) AS latest_balance,
        avg(balance) AS mean_balance,
        stddev_pop(balance) AS balance_volatility,
        max(balance) FILTER (month_back = 1)
            - max(balance) FILTER (month_back = 6) AS balance_change,
        count(*) FILTER (delay > 0) AS months_with_delay,
        max(delay) AS max_delay_months,
        max(delay) FILTER (month_back = 1) AS latest_delay_months,
        sum(paid) / nullif(sum(balance), 0) AS payment_to_total_bills,
        max(paid) FILTER (month_back = 1) AS latest_payment,
        avg(paid) AS mean_payment
    FROM monthly
    GROUP BY application_id
)
SELECT
    r.ID AS application_id,
    r.Y::INTEGER AS target,
    h.latest_balance AS exposure_proxy,
    r.X1 AS credit_limit,
    h.latest_balance / r.X1 AS latest_utilization,
    h.mean_balance / r.X1 AS mean_utilization,
    h.balance_volatility / r.X1 AS utilization_volatility,
    h.balance_change / r.X1 AS utilization_change,
    h.months_with_delay,
    h.max_delay_months,
    h.latest_delay_months,
    h.payment_to_total_bills,
    h.latest_payment / r.X1 AS latest_payment_to_limit,
    h.mean_payment / r.X1 AS mean_payment_to_limit,
    h.history_months
FROM uci_source r
JOIN history h ON h.application_id = r.ID
ORDER BY r.ID
