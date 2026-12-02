CREATE TABLE application_mart AS
WITH bureau_features AS (
    SELECT
        b.application_id,
        count(*) AS bureau_loan_count,
        count(*) FILTER (
            WHERE upper(b.credit_active) = 'ACTIVE' AND b.days_credit_update <= 0
        ) AS bureau_active_count,
        avg(b.credit_days_overdue) FILTER (
            WHERE b.days_credit_update <= 0 AND b.credit_days_overdue >= 0
        ) AS bureau_avg_days_overdue
    FROM bureau b
    JOIN applications a USING (application_id)
    WHERE b.days_credit < 0
    GROUP BY b.application_id
),
previous_features AS (
    SELECT
        p.application_id,
        count(*) AS prior_application_count,
        count(*) FILTER (WHERE upper(p.contract_status) = 'APPROVED') AS prior_approved_count,
        avg(CASE upper(p.contract_status) WHEN 'REFUSED' THEN 1.0 WHEN 'APPROVED' THEN 0.0 END)
            AS prior_refusal_rate
    FROM previous_applications p
    JOIN applications a USING (application_id)
    WHERE p.days_decision < 0
    GROUP BY p.application_id
),
scheduled_installments AS (
    SELECT
        i.application_id,
        i.previous_id,
        i.installment_version,
        i.installment_number,
        i.days_due,
        max(i.scheduled_amount) AS scheduled_amount,
        coalesce(sum(i.payment_amount) FILTER (
            WHERE i.days_paid <= i.days_due AND i.payment_amount >= 0
        ), 0) AS amount_paid_on_time,
        max(i.days_paid - i.days_due) FILTER (
            WHERE i.days_paid > i.days_due AND i.days_paid < 0 AND i.payment_amount > 0
        ) AS days_late_observed
    FROM installments i
    JOIN previous_applications p
      ON p.previous_id = i.previous_id AND p.application_id = i.application_id
    JOIN applications a ON a.application_id = i.application_id
    WHERE p.days_decision < 0 AND i.days_due < 0
      AND (i.days_paid < 0 OR (i.days_paid IS NULL AND i.payment_amount IS NULL))
      AND i.installment_version IS NOT NULL AND i.installment_number IS NOT NULL
    GROUP BY i.application_id, i.previous_id, i.installment_version, i.installment_number, i.days_due
    HAVING count(DISTINCT i.scheduled_amount) = 1 AND max(i.scheduled_amount) > 0
),
installment_features AS (
    SELECT
        application_id,
        count(*) AS scheduled_installment_count,
        avg(CASE WHEN amount_paid_on_time + 0.01 < scheduled_amount THEN 1.0 ELSE 0.0 END)
            AS installment_late_ratio,
        avg(days_late_observed) AS installment_avg_days_late
    FROM scheduled_installments
    GROUP BY application_id
)
SELECT
    a.application_id,
    a.target,
    a.credit_amount AS exposure_proxy,
    CASE WHEN a.income > 0 THEN a.income END AS reported_income,
    CASE WHEN a.income > 0 THEN a.credit_amount / a.income END AS credit_to_income,
    CASE WHEN a.income > 0 AND a.annuity >= 0 THEN a.annuity / a.income END AS annuity_to_income,
    CASE WHEN a.credit_amount > 0 AND a.annuity >= 0 THEN a.annuity / a.credit_amount END
        AS annuity_to_credit,
    coalesce(b.bureau_loan_count, 0) AS bureau_loan_count,
    coalesce(b.bureau_active_count, 0) AS bureau_active_count,
    b.bureau_avg_days_overdue,
    coalesce(p.prior_application_count, 0) AS prior_application_count,
    coalesce(p.prior_approved_count, 0) AS prior_approved_count,
    p.prior_refusal_rate,
    coalesce(i.scheduled_installment_count, 0) AS scheduled_installment_count,
    i.installment_late_ratio,
    i.installment_avg_days_late
FROM applications a
LEFT JOIN bureau_features b USING (application_id)
LEFT JOIN previous_features p USING (application_id)
LEFT JOIN installment_features i USING (application_id);
