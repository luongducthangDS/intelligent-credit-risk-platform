WITH bureau_extra AS (
    SELECT
        b.application_id,
        count(*) FILTER (WHERE b.days_credit >= -365) AS bureau_loans_last_year,
        count(*) FILTER (
            WHERE b.days_credit_update <= 0 AND b.credit_days_overdue > 0
        ) AS bureau_accounts_overdue,
        sum(greatest(x.AMT_CREDIT_SUM_DEBT, 0)) FILTER (
            WHERE b.days_credit_update <= 0 AND upper(b.credit_active) = 'ACTIVE'
              AND x.AMT_CREDIT_SUM_DEBT IS NOT NULL
        ) AS active_bureau_debt,
        sum(x.AMT_CREDIT_SUM_OVERDUE) FILTER (
            WHERE b.days_credit_update <= 0 AND x.AMT_CREDIT_SUM_OVERDUE >= 0
        ) / nullif(sum(x.AMT_CREDIT_SUM) FILTER (
            WHERE b.days_credit_update <= 0 AND x.AMT_CREDIT_SUM > 0
              AND x.AMT_CREDIT_SUM_OVERDUE >= 0
        ), 0) AS bureau_overdue_to_credit
    FROM bureau b
    JOIN applications a USING (application_id)
    JOIN bureau_terms x ON x.SK_ID_BUREAU = b.bureau_id
    WHERE b.days_credit < 0
    GROUP BY b.application_id
),
previous_extra AS (
    SELECT
        p.application_id,
        -max(p.days_decision) AS days_since_last_prior_decision,
        count(*) FILTER (WHERE p.days_decision >= -365) AS prior_applications_last_year,
        avg(CASE upper(p.contract_status) WHEN 'REFUSED' THEN 1.0 WHEN 'APPROVED' THEN 0.0 END)
            FILTER (WHERE p.days_decision >= -365) AS prior_refusal_rate_last_year
    FROM previous_applications p
    JOIN applications a USING (application_id)
    WHERE p.days_decision < 0
    GROUP BY p.application_id
)
SELECT
    m.*,
    a.EXT_SOURCE_1 AS external_score_1,
    a.EXT_SOURCE_2 AS external_score_2,
    a.EXT_SOURCE_3 AS external_score_3,
    list_avg([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS mean_external_score,
    list_count([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS observed_external_scores,
    CASE WHEN a.DAYS_EMPLOYED <= 0 THEN -a.DAYS_EMPLOYED / 365.25 END AS employment_years,
    CASE WHEN a.AMT_GOODS_PRICE > 0 AND m.exposure_proxy > 0
         THEN a.AMT_GOODS_PRICE / m.exposure_proxy END AS goods_to_credit,
    m.exposure_proxy AS applied_credit,
    CASE WHEN a.AMT_ANNUITY >= 0 THEN a.AMT_ANNUITY END AS application_annuity,
    CASE upper(a.NAME_CONTRACT_TYPE) WHEN 'REVOLVING LOANS' THEN 1 WHEN 'CASH LOANS' THEN 0 END AS is_revolving,
    CASE WHEN a.AMT_REQ_CREDIT_BUREAU_MON >= 0 THEN a.AMT_REQ_CREDIT_BUREAU_MON END AS bureau_requests_month,
    CASE WHEN a.AMT_REQ_CREDIT_BUREAU_QRT >= 0 THEN a.AMT_REQ_CREDIT_BUREAU_QRT END AS bureau_requests_quarter,
    CASE WHEN a.AMT_REQ_CREDIT_BUREAU_YEAR >= 0 THEN a.AMT_REQ_CREDIT_BUREAU_YEAR END AS bureau_requests_year,
    coalesce(b.bureau_loans_last_year, 0) AS bureau_loans_last_year,
    coalesce(b.bureau_accounts_overdue, 0) AS bureau_accounts_overdue,
    CASE WHEN m.reported_income > 0 THEN b.active_bureau_debt / m.reported_income END AS active_bureau_debt_to_income,
    b.bureau_overdue_to_credit,
    p.days_since_last_prior_decision,
    coalesce(p.prior_applications_last_year, 0) AS prior_applications_last_year,
    p.prior_refusal_rate_last_year
FROM application_mart m
JOIN snapshot_fields a ON a.SK_ID_CURR = m.application_id
LEFT JOIN bureau_extra b USING (application_id)
LEFT JOIN previous_extra p USING (application_id)
ORDER BY m.application_id
