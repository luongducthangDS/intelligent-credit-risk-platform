"""Point-in-time feature blocks for the Home Credit cross-fitted benchmark."""

from pathlib import Path

from .data import ENRICHED_APPLICATION_FEATURES, ENRICHED_FEATURES


APPLICATION_FEATURES = ENRICHED_APPLICATION_FEATURES + [
    "external_score_min", "external_score_max", "external_score_spread", "goods_to_income",
    "days_since_registration", "days_since_id_change", "days_since_phone_change",
    "bureau_requests_hour", "bureau_requests_day", "bureau_requests_week",
    "documents_provided", "uses_work_phone", "income_is_wage", "income_is_pension",
]
RELATIONAL_FEATURES = [
    "bureau_loans_180d", "bureau_loans_2y", "bureau_days_since_last_loan",
    "bureau_active_debt_ratio", "bureau_active_debt_max", "bureau_overdue_amount_max",
    "bureau_overdue_days_max", "bureau_overdue_days_mean", "bureau_prolonged_loans",
    "bureau_credit_card_count", "bureau_consumer_credit_count", "bureau_active_share",
    "prior_decisions_90d", "prior_decisions_180d", "prior_accepted_365d",
    "prior_refused_365d", "prior_days_since_last_refusal", "prior_approved_amount_mean",
    "prior_approved_amount_max", "prior_approved_term_mean", "prior_approved_credit_to_requested",
    "prior_latest_approved_credit", "prior_latest_approved_annuity",
    "prior_approved_amount_to_current", "prior_latest_approval_days",
    "payments_due_90d", "payments_due_365d", "payments_late_rate_90d", "payments_late_rate_365d",
    "payments_shortfall_share_365d", "payments_recent_max_delay", "payments_days_since_last_late",
    "payments_underpaid_count", "payments_recent_avg_late_days",
]
FULL_FEATURES = APPLICATION_FEATURES + [
    feature for feature in ENRICHED_FEATURES if feature not in ENRICHED_APPLICATION_FEATURES
] + RELATIONAL_FEATURES


def augment_mart(con, inputs: dict) -> None:
    projections = {
        "app_more": ("applications", """
            SK_ID_CURR, EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3, AMT_GOODS_PRICE,
            DAYS_REGISTRATION, DAYS_ID_PUBLISH, DAYS_LAST_PHONE_CHANGE,
            AMT_REQ_CREDIT_BUREAU_HOUR, AMT_REQ_CREDIT_BUREAU_DAY, AMT_REQ_CREDIT_BUREAU_WEEK,
            FLAG_WORK_PHONE, NAME_INCOME_TYPE,
            """ + " + ".join(f"coalesce(FLAG_DOCUMENT_{i}, 0)" for i in range(2, 22)) + " AS document_count"),
        "bureau_more": ("bureau", """
            SK_ID_BUREAU, CREDIT_TYPE, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT,
            AMT_CREDIT_SUM_OVERDUE, CNT_CREDIT_PROLONG
        """),
        "previous_more": ("previous_applications", """
            SK_ID_PREV, AMT_APPLICATION, AMT_CREDIT, AMT_ANNUITY, CNT_PAYMENT
        """),
    }
    for table, (source, columns) in projections.items():
        con.execute(f"CREATE TEMP TABLE {table} AS SELECT {columns} FROM read_parquet(?)", [inputs[source]])
    query = Path(__file__).resolve().parents[1] / "sql/home_credit_research.sql"
    con.execute(query.read_text(encoding="utf-8"))
