CREATE TEMP TABLE research_mart AS
WITH b AS (
    SELECT
        x.application_id,
        count(*) FILTER (x.days_credit >= -180) AS bureau_loans_180d,
        count(*) FILTER (x.days_credit >= -730) AS bureau_loans_2y,
        -max(x.days_credit) AS bureau_days_since_last_loan,
        sum(greatest(e.AMT_CREDIT_SUM_DEBT, 0)) FILTER (active AND e.AMT_CREDIT_SUM_DEBT IS NOT NULL AND e.AMT_CREDIT_SUM > 0)
          / nullif(sum(e.AMT_CREDIT_SUM) FILTER (active AND e.AMT_CREDIT_SUM_DEBT IS NOT NULL AND e.AMT_CREDIT_SUM > 0), 0)
          AS bureau_active_debt_ratio,
        max(e.AMT_CREDIT_SUM_DEBT) FILTER (active AND e.AMT_CREDIT_SUM_DEBT >= 0) AS bureau_active_debt_max,
        max(e.AMT_CREDIT_SUM_OVERDUE) FILTER (timely AND e.AMT_CREDIT_SUM_OVERDUE >= 0) AS bureau_overdue_amount_max,
        max(x.credit_days_overdue) FILTER (timely AND x.credit_days_overdue >= 0) AS bureau_overdue_days_max,
        avg(x.credit_days_overdue) FILTER (timely AND x.credit_days_overdue > 0) AS bureau_overdue_days_mean,
        count(*) FILTER (timely AND e.CNT_CREDIT_PROLONG > 0) AS bureau_prolonged_loans,
        count(*) FILTER (lower(e.CREDIT_TYPE) = 'credit card') AS bureau_credit_card_count,
        count(*) FILTER (lower(e.CREDIT_TYPE) = 'consumer credit') AS bureau_consumer_credit_count,
        count(*) FILTER (active) * 1.0 / nullif(count(*) FILTER (timely), 0) AS bureau_active_share
    FROM (
        SELECT *, days_credit_update <= 0 AS timely,
               days_credit_update <= 0 AND upper(credit_active) = 'ACTIVE' AS active
        FROM bureau
        WHERE days_credit < 0
    ) x
    JOIN bureau_more e ON e.SK_ID_BUREAU = x.bureau_id
    JOIN applications a USING (application_id)
    GROUP BY x.application_id
),
p AS (
    SELECT
        x.application_id,
        count(*) FILTER (x.days_decision >= -90) AS prior_decisions_90d,
        count(*) FILTER (x.days_decision >= -180) AS prior_decisions_180d,
        count(*) FILTER (x.days_decision >= -365 AND approved) AS prior_accepted_365d,
        count(*) FILTER (x.days_decision >= -365 AND refused) AS prior_refused_365d,
        -max(x.days_decision) FILTER (refused) AS prior_days_since_last_refusal,
        avg(e.AMT_CREDIT) FILTER (approved AND e.AMT_CREDIT > 0) AS prior_approved_amount_mean,
        max(e.AMT_CREDIT) FILTER (approved AND e.AMT_CREDIT > 0) AS prior_approved_amount_max,
        avg(e.CNT_PAYMENT) FILTER (approved AND e.CNT_PAYMENT > 0) AS prior_approved_term_mean,
        avg(e.AMT_CREDIT / e.AMT_APPLICATION) FILTER (approved AND e.AMT_CREDIT > 0 AND e.AMT_APPLICATION > 0)
          AS prior_approved_credit_to_requested,
        first(e.AMT_CREDIT ORDER BY x.days_decision DESC, x.previous_id DESC) FILTER (approved)
          AS prior_latest_approved_credit,
        first(e.AMT_ANNUITY ORDER BY x.days_decision DESC, x.previous_id DESC) FILTER (approved)
          AS prior_latest_approved_annuity,
        -max(x.days_decision) FILTER (approved) AS prior_latest_approval_days
    FROM (
        SELECT *, upper(contract_status) = 'APPROVED' AS approved, upper(contract_status) = 'REFUSED' AS refused
        FROM previous_applications WHERE days_decision < 0
    ) x
    JOIN previous_more e ON e.SK_ID_PREV = x.previous_id
    JOIN applications a USING (application_id)
    GROUP BY x.application_id
),
scheduled AS (
    SELECT
        i.application_id, i.previous_id, i.installment_version, i.installment_number, i.days_due,
        max(i.scheduled_amount) AS amount_due,
        coalesce(sum(i.payment_amount) FILTER (i.days_paid <= i.days_due AND i.payment_amount >= 0), 0) AS amount_on_time,
        coalesce(sum(i.payment_amount) FILTER (i.days_paid < 0 AND i.payment_amount >= 0), 0) AS amount_at_application,
        max(i.days_paid - i.days_due) FILTER (i.days_paid > i.days_due AND i.days_paid < 0 AND i.payment_amount > 0) AS delay
    FROM installments i
    JOIN previous_applications p ON p.previous_id = i.previous_id AND p.application_id = i.application_id
    JOIN applications a ON a.application_id = i.application_id
    WHERE p.days_decision < 0 AND i.days_due < 0
      AND (i.days_paid < 0 OR (i.days_paid IS NULL AND i.payment_amount IS NULL))
      AND i.installment_number IS NOT NULL AND i.installment_version IS NOT NULL
    GROUP BY ALL
    HAVING count(DISTINCT i.scheduled_amount) = 1 AND max(i.scheduled_amount) > 0
),
i AS (
    SELECT application_id,
        count(*) FILTER (days_due >= -90) AS payments_due_90d,
        count(*) FILTER (days_due >= -365) AS payments_due_365d,
        avg(CASE WHEN amount_on_time + 0.01 < amount_due THEN 1.0 ELSE 0.0 END) FILTER (days_due >= -90) AS payments_late_rate_90d,
        avg(CASE WHEN amount_on_time + 0.01 < amount_due THEN 1.0 ELSE 0.0 END) FILTER (days_due >= -365) AS payments_late_rate_365d,
        sum(greatest(amount_due - amount_on_time, 0)) FILTER (days_due >= -365)
          / nullif(sum(amount_due) FILTER (days_due >= -365), 0) AS payments_shortfall_share_365d,
        max(delay) FILTER (days_due >= -365) AS payments_recent_max_delay,
        -max(days_due) FILTER (amount_on_time + 0.01 < amount_due) AS payments_days_since_last_late,
        count(*) FILTER (amount_at_application + 0.01 < amount_due) AS payments_underpaid_count,
        avg(delay) FILTER (days_due >= -365) AS payments_recent_avg_late_days
    FROM scheduled
    GROUP BY application_id
)
SELECT m.*,
    list_min([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS external_score_min,
    list_max([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS external_score_max,
    external_score_max - external_score_min AS external_score_spread,
    CASE WHEN a.AMT_GOODS_PRICE > 0 AND m.reported_income > 0 THEN a.AMT_GOODS_PRICE / m.reported_income END AS goods_to_income,
    CASE WHEN a.DAYS_REGISTRATION <= 0 THEN -a.DAYS_REGISTRATION END AS days_since_registration,
    CASE WHEN a.DAYS_ID_PUBLISH <= 0 THEN -a.DAYS_ID_PUBLISH END AS days_since_id_change,
    CASE WHEN a.DAYS_LAST_PHONE_CHANGE <= 0 THEN -a.DAYS_LAST_PHONE_CHANGE END AS days_since_phone_change,
    CASE WHEN a.AMT_REQ_CREDIT_BUREAU_HOUR >= 0 THEN a.AMT_REQ_CREDIT_BUREAU_HOUR END AS bureau_requests_hour,
    CASE WHEN a.AMT_REQ_CREDIT_BUREAU_DAY >= 0 THEN a.AMT_REQ_CREDIT_BUREAU_DAY END AS bureau_requests_day,
    CASE WHEN a.AMT_REQ_CREDIT_BUREAU_WEEK >= 0 THEN a.AMT_REQ_CREDIT_BUREAU_WEEK END AS bureau_requests_week,
    a.document_count AS documents_provided,
    a.FLAG_WORK_PHONE AS uses_work_phone,
    CASE WHEN a.NAME_INCOME_TYPE IS NOT NULL THEN (a.NAME_INCOME_TYPE IN ('Working', 'Commercial associate'))::INT END AS income_is_wage,
    CASE WHEN a.NAME_INCOME_TYPE IS NOT NULL THEN (a.NAME_INCOME_TYPE = 'Pensioner')::INT END AS income_is_pension,
    b.* EXCLUDE(application_id), p.* EXCLUDE(application_id), i.* EXCLUDE(application_id),
    CASE WHEN m.exposure_proxy > 0 THEN p.prior_approved_amount_mean / m.exposure_proxy END AS prior_approved_amount_to_current
FROM enriched_mart m
JOIN app_more a ON a.SK_ID_CURR = m.application_id
LEFT JOIN b USING (application_id)
LEFT JOIN p USING (application_id)
LEFT JOIN i USING (application_id)
ORDER BY m.application_id
