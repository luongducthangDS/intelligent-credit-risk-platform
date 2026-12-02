"""Transform the official UCI card-client release into one row per account."""

from hashlib import sha256
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .data import ROOT, segment_summary

UCI_BASE_FEATURES = ["credit_limit", "latest_utilization"]
UCI_FEATURES = UCI_BASE_FEATURES + [
    "mean_utilization",
    "utilization_volatility",
    "utilization_change",
    "months_with_delay",
    "max_delay_months",
    "latest_delay_months",
    "payment_to_total_bills",
    "latest_payment_to_limit",
    "mean_payment_to_limit",
]


def load_uci_mart(source: Path) -> tuple[pd.DataFrame, dict]:
    if not source.is_file():
        raise ValueError(f"UCI CSV does not exist: {source}")
    input_columns = ["X1", *(f"X{i}" for i in range(6, 24))]
    projections = ", ".join(f"{col}::DOUBLE AS {col}" for col in input_columns)
    invalid_conditions = " OR ".join(
        f"{col} IS NULL OR NOT isfinite({col})" for col in input_columns
    )
    with duckdb.connect() as con:
        con.execute(
            f"CREATE TABLE uci_source AS SELECT ID::DOUBLE AS ID, Y::DOUBLE AS Y, {projections} "
            "FROM read_csv(?, header=true)",
            [str(source)],
        )
        rows, unique_ids, invalid = con.execute(
            "SELECT count(*), count(DISTINCT ID), count(*) FILTER ("
            "WHERE ID IS NULL OR NOT isfinite(ID) OR ID <> trunc(ID) OR ID <= 0 "
            "OR Y IS NULL OR Y NOT IN (0, 1) OR X1 <= 0 OR "
            f"{invalid_conditions}) FROM uci_source"
        ).fetchone()
        if not rows or unique_ids != rows or invalid:
            raise ValueError(f"Invalid UCI input: rows={rows}, distinct IDs={unique_ids}, invalid={invalid}")
        mart = con.execute((ROOT / "sql" / "uci_card_mart.sql").read_text(encoding="utf-8-sig")).df()
    if len(mart) != rows or not mart.application_id.is_unique or not mart.history_months.eq(6).all():
        raise ValueError("UCI account or monthly history grain reconciliation failed")
    mart["application_id"] = mart.application_id.astype("int64")
    mart.loc[:, UCI_FEATURES] = mart.loc[:, UCI_FEATURES].replace([np.inf, -np.inf], np.nan)
    quality = {
        "source_rows": {"card_clients": rows, "normalized_monthly_rows": int(mart.history_months.sum())},
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "mart_rows": len(mart),
        "target_events": int(mart.target.sum()),
        "feature_null_counts": {key: int(value) for key, value in mart[UCI_FEATURES].isna().sum().items()},
    }
    return mart, quality


def uci_segment_summary(mart: pd.DataFrame) -> pd.DataFrame:
    return segment_summary(
        mart,
        feature="latest_utilization",
        bounds=(0.25, 0.50, 0.75),
        labels=("<=25%", "25–50%", "50–75%", ">75%"),
    )
