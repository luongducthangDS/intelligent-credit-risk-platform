"""Create deterministic fictional CSVs that match the required Home Credit columns."""

from pathlib import Path

import numpy as np
import pandas as pd


def create_demo(destination: Path, size: int, seed: int) -> None:
    if size < 1000:
        raise ValueError("Demo needs at least 1000 applications for the four-way split")
    rng = np.random.default_rng(seed)
    application = np.arange(100001, 100001 + size)
    income = rng.lognormal(12, 0.45, size)
    burden = rng.uniform(0.035, 0.42, size)
    loan = income * rng.uniform(1.0, 5.5, size)
    latent = rng.normal(0, 1, size)

    prior_count = rng.poisson(1.8, size)
    approved_prior = np.repeat(np.arange(size), prior_count)
    prior_id = np.arange(250001, 250001 + len(approved_prior))
    prior_status = np.where(
        rng.random(len(prior_id)) < 0.22 + 0.11 * (latent[approved_prior] > 0.8),
        "Refused", "Approved"
    )
    previous = pd.DataFrame({
        "SK_ID_CURR": application[approved_prior],
        "SK_ID_PREV": prior_id,
        "NAME_CONTRACT_STATUS": prior_status,
        "DAYS_DECISION": -rng.integers(500, 1700, len(prior_id)),
    })

    external_count = rng.poisson(2.1, size)
    external = np.repeat(np.arange(size), external_count)
    external_id = np.arange(600001, 600001 + len(external))
    bureau = pd.DataFrame({
        "SK_ID_CURR": application[external],
        "SK_ID_BUREAU": external_id,
        "CREDIT_ACTIVE": rng.choice(["Active", "Closed"], len(external), p=[0.38, 0.62]),
        "DAYS_CREDIT": -rng.integers(45, 1600, len(external)),
        "DAYS_CREDIT_UPDATE": -rng.integers(0, 45, len(external)),
        "CREDIT_DAY_OVERDUE": rng.poisson(np.maximum(0.03, 0.3 + 0.35 * latent[external])),
    })

    approved = prior_status == "Approved"
    repay_application = np.repeat(approved_prior[approved], 8)
    repay_id = np.repeat(prior_id[approved], 8)
    installment = np.tile(np.arange(1, 9), int(approved.sum()))
    due_day = np.tile(np.arange(-270, -30, 30), int(approved.sum()))
    p_late = 1 / (1 + np.exp(1.6 - 0.65 * latent[repay_application]))
    late = rng.random(len(repay_id)) < p_late
    missed = rng.random(len(repay_id)) < 0.025
    paid_day = due_day + np.where(late, rng.integers(1, 25, len(repay_id)), -rng.integers(0, 5, len(repay_id)))
    amount = rng.integers(50, 250, len(repay_id)) * 10
    installments = pd.DataFrame({
        "SK_ID_CURR": application[repay_application],
        "SK_ID_PREV": repay_id,
        "NUM_INSTALMENT_VERSION": 1,
        "NUM_INSTALMENT_NUMBER": installment,
        "DAYS_INSTALMENT": due_day,
        "DAYS_ENTRY_PAYMENT": np.where(missed, np.nan, paid_day),
        "AMT_INSTALMENT": amount,
        "AMT_PAYMENT": np.where(missed, np.nan, amount),
    })

    event_probability = 1 / (1 + np.exp(-(-4.1 + 5.0 * burden + 1.03 * latent)))
    applications = pd.DataFrame({
        "SK_ID_CURR": application,
        "TARGET": rng.binomial(1, event_probability),
        "AMT_INCOME_TOTAL": np.where(rng.random(size) < 0.02, 0, income).round(2),
        "AMT_CREDIT": loan.round(2),
        "AMT_ANNUITY": (burden * income).round(2),
    })

    destination.mkdir(parents=True, exist_ok=False)
    for filename, frame in (
        ("application_train.csv", applications),
        ("bureau.csv", bureau),
        ("previous_application.csv", previous),
        ("installments_payments.csv", installments),
    ):
        frame.to_csv(destination / filename, index=False)
