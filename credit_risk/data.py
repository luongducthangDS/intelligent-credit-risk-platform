"""Validate the official input contract and materialize the application grain."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COLUMNS = {
    "applications": (
        "application_train.csv",
        """SK_ID_CURR::BIGINT AS application_id, TARGET::DOUBLE AS target,
           AMT_INCOME_TOTAL::DOUBLE AS income, AMT_CREDIT::DOUBLE AS credit_amount,
           AMT_ANNUITY::DOUBLE AS annuity""",
    ),
    "bureau": (
        "bureau.csv",
        """SK_ID_CURR::BIGINT AS application_id, SK_ID_BUREAU::BIGINT AS bureau_id,
           CREDIT_ACTIVE AS credit_active, DAYS_CREDIT::DOUBLE AS days_credit,
           DAYS_CREDIT_UPDATE::DOUBLE AS days_credit_update,
           CREDIT_DAY_OVERDUE::DOUBLE AS credit_days_overdue""",
    ),
    "previous_applications": (
        "previous_application.csv",
        """SK_ID_CURR::BIGINT AS application_id, SK_ID_PREV::BIGINT AS previous_id,
           NAME_CONTRACT_STATUS AS contract_status, DAYS_DECISION::DOUBLE AS days_decision""",
    ),
    "installments": (
        "installments_payments.csv",
        """SK_ID_CURR::BIGINT AS application_id, SK_ID_PREV::BIGINT AS previous_id,
           NUM_INSTALMENT_VERSION::DOUBLE AS installment_version,
           NUM_INSTALMENT_NUMBER::BIGINT AS installment_number,
           DAYS_INSTALMENT::DOUBLE AS days_due, DAYS_ENTRY_PAYMENT::DOUBLE AS days_paid,
           AMT_INSTALMENT::DOUBLE AS scheduled_amount, AMT_PAYMENT::DOUBLE AS payment_amount""",
    ),
}
APPLICATION_FEATURES = ["reported_income", "credit_to_income", "annuity_to_income", "annuity_to_credit"]
HISTORY_FEATURES = [
    "bureau_loan_count",
    "bureau_active_count",
    "bureau_avg_days_overdue",
    "prior_application_count",
    "prior_approved_count",
    "prior_refusal_rate",
    "scheduled_installment_count",
    "installment_late_ratio",
    "installment_avg_days_late",
]
FEATURES = APPLICATION_FEATURES + HISTORY_FEATURES
ENRICHED_APPLICATION_FEATURES = APPLICATION_FEATURES + [
    "external_score_1", "external_score_2", "external_score_3",
    "mean_external_score", "observed_external_scores", "employment_years",
    "goods_to_credit", "applied_credit", "application_annuity", "is_revolving",
    "bureau_requests_month", "bureau_requests_quarter", "bureau_requests_year",
]
ENRICHED_FEATURES = ENRICHED_APPLICATION_FEATURES + HISTORY_FEATURES + [
    "bureau_loans_last_year", "bureau_accounts_overdue", "active_bureau_debt_to_income",
    "bureau_overdue_to_credit", "days_since_last_prior_decision",
    "prior_applications_last_year", "prior_refusal_rate_last_year",
]


def load_mart(
    source: Path, scratch: Path, *, parquet: bool = False, enriched: bool = False, research: bool = False
) -> tuple[pd.DataFrame, dict]:
    if research and not (parquet and enriched):
        raise ValueError("Research features require the enriched Parquet input")
    if parquet:
        inputs = {
            table: [str(path) for path in sorted((source / Path(filename).stem).glob("*.parquet")) if path.is_file()]
            for table, (filename, _) in SOURCE_COLUMNS.items()
        }
        missing = [Path(SOURCE_COLUMNS[table][0]).stem for table, paths in inputs.items() if not paths]
        if missing:
            raise ValueError(f"Missing required Parquet directories in {source}: {', '.join(missing)}")
        reader = "read_parquet(?)"
    else:
        missing = [filename for filename, _ in SOURCE_COLUMNS.values() if not (source / filename).is_file()]
        if missing:
            raise ValueError(f"Missing required CSVs in {source}: {', '.join(missing)}")
        inputs = {table: str(source / filename) for table, (filename, _) in SOURCE_COLUMNS.items()}
        reader = "read_csv(?, header=true, all_varchar=true)"

    with duckdb.connect(str(scratch / "pipeline.duckdb")) as con:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='3GB'")
        counts = {}
        for table, (_, projection) in SOURCE_COLUMNS.items():
            con.execute(f"CREATE TABLE {table} AS SELECT {projection} FROM {reader}", [inputs[table]])
            counts[table] = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

        for table, key in [
            ("applications", "application_id"),
            ("bureau", "bureau_id"),
            ("previous_applications", "previous_id"),
        ]:
            duplicates = con.execute(f"SELECT count(*) - count(DISTINCT {key}) FROM {table}").fetchone()[0]
            if duplicates:
                raise ValueError(f"{table}.{key} has {duplicates} missing or duplicate keys")
        if not counts["applications"]:
            raise ValueError("Application input contains no labelled applications")
        invalid_apps = con.execute("""
            SELECT count(*) FROM applications
            WHERE target IS NULL OR target NOT IN (0, 1)
               OR credit_amount IS NULL OR NOT isfinite(credit_amount) OR credit_amount < 0
        """).fetchone()[0]
        if invalid_apps:
            raise ValueError(f"{invalid_apps} applications have an invalid target or exposure proxy")

        outside_cohort = {}
        for table in ("bureau", "previous_applications", "installments"):
            bad_keys = con.execute(f"SELECT count(*) FROM {table} WHERE application_id IS NULL").fetchone()[0]
            if bad_keys:
                raise ValueError(f"{table}.application_id has {bad_keys} missing keys")
            outside_cohort[table] = con.execute(
                f"SELECT count(*) FROM {table} ANTI JOIN applications USING (application_id)"
            ).fetchone()[0]

        checks = con.execute("""
            SELECT
              (SELECT count(*) FROM bureau WHERE days_credit IS NULL OR days_credit >= 0)
                AS bureau_start_unavailable_at_application,
              (SELECT count(*) FROM bureau WHERE days_credit_update IS NULL OR days_credit_update > 0)
                AS bureau_update_unavailable_at_application,
              (SELECT count(*) FROM previous_applications WHERE days_decision IS NULL OR days_decision >= 0)
                AS previous_decisions_unavailable_at_application,
              (SELECT count(*) FROM installments WHERE days_due IS NULL OR days_due >= 0)
                AS installment_due_unavailable_at_application,
              (SELECT count(*) FROM installments WHERE days_paid >= 0)
                AS payments_on_or_after_application,
              (SELECT count(*) FROM installments WHERE days_paid IS NULL AND payment_amount IS NOT NULL)
                AS payments_without_observed_date,
              (SELECT count(*) FROM installments i ANTI JOIN previous_applications p
                ON p.previous_id = i.previous_id AND p.application_id = i.application_id)
                AS installments_without_matching_previous_application,
              (SELECT count(*) FROM installments WHERE installment_version IS NULL OR installment_number IS NULL)
                AS installments_without_valid_period_key,
              (SELECT count(*) FROM (
                 SELECT i.application_id, i.previous_id, i.installment_version,
                        i.installment_number, i.days_due
                 FROM installments i
                 JOIN previous_applications p
                   ON p.previous_id = i.previous_id AND p.application_id = i.application_id
                 JOIN applications a ON a.application_id = i.application_id
                 WHERE p.days_decision < 0 AND i.days_due < 0
                   AND (i.days_paid < 0 OR (i.days_paid IS NULL AND i.payment_amount IS NULL))
                   AND i.installment_version IS NOT NULL AND i.installment_number IS NOT NULL
                 GROUP BY ALL
                 HAVING count(DISTINCT i.scheduled_amount) != 1 OR max(i.scheduled_amount) <= 0
              )) AS due_periods_with_invalid_scheduled_amount
        """)
        availability = dict(zip([col[0] for col in checks.description], checks.fetchone(), strict=True))
        con.execute((ROOT / "sql" / "application_mart.sql").read_text(encoding="utf-8-sig"))
        if enriched:
            con.execute(f"""
                CREATE TEMP TABLE snapshot_fields AS
                SELECT SK_ID_CURR, EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3,
                       DAYS_EMPLOYED, AMT_GOODS_PRICE, AMT_ANNUITY, NAME_CONTRACT_TYPE,
                       AMT_REQ_CREDIT_BUREAU_MON, AMT_REQ_CREDIT_BUREAU_QRT, AMT_REQ_CREDIT_BUREAU_YEAR
                FROM {reader}
            """, [inputs["applications"]])
            con.execute(f"""
                CREATE TEMP TABLE bureau_terms AS
                SELECT SK_ID_BUREAU, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT, AMT_CREDIT_SUM_OVERDUE
                FROM {reader}
            """, [inputs["bureau"]])
            query = (ROOT / "sql" / "home_credit_enriched.sql").read_text(encoding="utf-8-sig")
            if research:
                from .research_features import augment_mart

                con.execute(f"CREATE TEMP TABLE enriched_mart AS {query}")
                augment_mart(con, inputs)
                mart = con.execute("SELECT * FROM research_mart ORDER BY application_id").df()
            else:
                mart = con.execute(query).df()
        else:
            mart = con.execute("SELECT * FROM application_mart ORDER BY application_id").df()

    if len(mart) != counts["applications"] or not mart.application_id.is_unique:
        raise ValueError("Application grain reconciliation failed")
    mart["target"] = mart.target.astype(int)
    if research:
        from .research_features import FULL_FEATURES

        feature_columns = FULL_FEATURES
    else:
        feature_columns = ENRICHED_FEATURES if enriched else FEATURES
    mart.loc[:, feature_columns] = mart.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan)
    quality = {
        "source_rows": counts,
        "out_of_labelled_cohort": outside_cohort,
        "availability_and_key_checks": availability,
        "mart_rows": len(mart),
        "target_events": int(mart.target.sum()),
        "feature_null_counts": {key: int(value) for key, value in mart[feature_columns].isna().sum().items()},
    }
    return mart, quality


def segment_summary(
    mart: pd.DataFrame,
    feature: str = "annuity_to_income",
    bounds: tuple[float, ...] = (0.10, 0.20, 0.35),
    labels: tuple[str, ...] = ("<=10%", "10–20%", "20–35%", ">35%"),
) -> pd.DataFrame:
    """Report fixed numeric bands and 95% Wilson intervals."""
    bucket = pd.cut(
        mart[feature],
        bins=[-np.inf, *bounds, np.inf],
        labels=labels,
        ordered=False,
    ).cat.add_categories(["Unknown"]).fillna("Unknown")
    result = mart.groupby(bucket, observed=False).target.agg(applications="size", events="sum").reset_index()
    result = result.rename(columns={feature: f"{feature}_band"})
    n = result.applications.replace(0, np.nan)
    p = result.events / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    midpoint = (p + z**2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    result["event_rate"] = p
    result["wilson_low"] = (midpoint - half_width).clip(lower=0)
    result["wilson_high"] = (midpoint + half_width).clip(upper=1)
    return result
