from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from credit_risk.__main__ import run
from credit_risk.data import load_mart, segment_summary
from credit_risk.model import split_applications
from credit_risk.policy import policy_summary, threshold_for_coverage


class DataContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write(self, filename, header, rows):
        text = "\n".join([header, *rows, ""])
        (self.root / filename).write_text(text, encoding="utf-8")

    def fixture(self):
        self.write(
            "application_train.csv",
            "SK_ID_CURR,TARGET,AMT_INCOME_TOTAL,AMT_CREDIT,AMT_ANNUITY",
            ["1,1,1000,3000,220", "2,0,0,1000,200"],
        )
        self.write(
            "bureau.csv",
            "SK_ID_CURR,SK_ID_BUREAU,CREDIT_ACTIVE,DAYS_CREDIT,DAYS_CREDIT_UPDATE,CREDIT_DAY_OVERDUE",
            ["1,11,Active,-10,-1,12", "1,12,Active,1,2,500", "1,13,Active,-30,2,250", "9,19,Closed,-30,-1,0"],
        )
        self.write(
            "previous_application.csv",
            "SK_ID_CURR,SK_ID_PREV,NAME_CONTRACT_STATUS,DAYS_DECISION",
            ["1,111,Approved,-400", "1,112,Refused,-200", "1,113,Approved,1"],
        )
        self.write(
            "installments_payments.csv",
            "SK_ID_CURR,SK_ID_PREV,NUM_INSTALMENT_VERSION,NUM_INSTALMENT_NUMBER,DAYS_INSTALMENT,"
            "DAYS_ENTRY_PAYMENT,AMT_INSTALMENT,AMT_PAYMENT",
            [
                "1,111,1,1,-120,-125,200,100",
                "1,111,1,1,-120,-110,200,100",
                "1,111,1,2,-90,-95,100,100",
                "1,111,1,3,-30,2,100,100",
                "1,111,1,7,-30,,100,",
                "1,111,1,4,1,-2,100,100",
                "1,113,1,5,-30,-35,100,100",
                "1,777,1,1,-30,-35,100,100",
                "1,111,1,6,-30,-35,100,100",
                "1,111,1,6,-30,-35,90,90",
            ],
        )

    def test_mart_grain_cutoff_installments_and_missing_history(self):
        self.fixture()
        mart, info = load_mart(self.root, self.root)
        self.assertEqual(mart.application_id.tolist(), [1, 2])
        first = mart.iloc[0]
        self.assertAlmostEqual(first.annuity_to_income, 0.22)
        self.assertEqual(first.bureau_loan_count, 2)
        self.assertEqual(first.bureau_active_count, 1)
        self.assertEqual(first.bureau_avg_days_overdue, 12)
        self.assertEqual(first.prior_application_count, 2)
        self.assertEqual(first.prior_refusal_rate, 0.5)
        self.assertEqual(first.scheduled_installment_count, 3)
        self.assertAlmostEqual(first.installment_late_ratio, 2 / 3)
        self.assertEqual(first.installment_avg_days_late, 10)
        self.assertTrue(np.isnan(mart.iloc[1].annuity_to_income))
        self.assertTrue(np.isnan(mart.iloc[1].installment_late_ratio))
        self.assertEqual(info["out_of_labelled_cohort"]["bureau"], 1)
        self.assertEqual(info["availability_and_key_checks"]["due_periods_with_invalid_scheduled_amount"], 1)
        self.assertEqual(info["availability_and_key_checks"]["payments_on_or_after_application"], 1)
        self.assertEqual(info["availability_and_key_checks"]["installments_without_matching_previous_application"], 1)
        segments = segment_summary(mart)
        self.assertEqual(segments.applications.sum(), 2)
        unknown = segments.loc[segments.annuity_to_income_band == "Unknown"].iloc[0]
        self.assertEqual(unknown.applications, 1)

    def test_duplicate_application_is_rejected(self):
        self.fixture()
        self.write(
            "application_train.csv",
            "SK_ID_CURR,TARGET,AMT_INCOME_TOTAL,AMT_CREDIT,AMT_ANNUITY",
            ["1,1,10,30,22", "1,1,10,30,22"],
        )
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            load_mart(self.root, self.root)

    def test_missing_input_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Missing required CSVs"):
            load_mart(self.root, self.root)


class EvaluationTests(unittest.TestCase):
    def test_stratified_partitions_are_disjoint_and_deterministic(self):
        mart = pd.DataFrame({"application_id": range(1000), "target": [0] * 900 + [1] * 100})
        parts = split_applications(mart, 42)
        repeated = split_applications(mart, 42)
        seen = set()
        for name, size in {"fit": 600, "calibration": 150, "policy": 100, "holdout": 150}.items():
            frame = parts[name]
            ids = set(frame.application_id)
            self.assertEqual(len(ids), size)
            self.assertEqual(frame.target.sum(), size // 10)
            self.assertFalse(ids & seen)
            self.assertEqual(ids, set(repeated[name].application_id))
            seen |= ids
        self.assertEqual(len(seen), len(mart))

    def test_policy_ties_missing_scores_and_lgd(self):
        scores = np.array([0.1, 0.2, 0.2, np.nan])
        self.assertEqual(threshold_for_coverage(scores, 0.75), 0.2)
        self.assertEqual(threshold_for_coverage(scores, 0.50), 0.1)
        holdout = pd.DataFrame({
            "probability": [0.1, 0.2, 0.2, 0.7],
            "annuity_to_income": scores,
            "target": [0, 1, 0, 1],
            "exposure_proxy": [100, 200, 300, 1000],
        })
        result = policy_summary(holdout, 0.2, 0.45, "annuity_to_income")
        self.assertEqual(result["approved"], 3)
        self.assertEqual(result["approved_events"], 1)
        self.assertEqual(result["review_recall"], 0.5)
        self.assertAlmostEqual(result["simulated_loss"], 49.5)
        self.assertAlmostEqual(policy_summary(holdout, 0.2, 0.90)["simulated_loss"], 99)
        self.assertEqual(policy_summary(holdout, 0.1, 0.45)["approved"], 1)
        self.assertIsNone(policy_summary(holdout, 0.01, 0.45)["approved_event_rate"])

    def test_end_to_end_demo_writes_reconciled_outputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "demo"
            result = run(None, output, seed=42, coverage=0.7, demo_size=1500)
            self.assertEqual(result["data_source"], "synthetic_demo")
            self.assertEqual(result["application_splits"]["holdout"]["rows"], 225)
            self.assertLess(result["shap"]["max_additivity_error"], 1e-7)
            for filename in (
                "metrics.json", "quality.json", "segments.csv", "calibration.csv",
                "policy.csv", "feature_importance.csv", "holdout.parquet", "explanations.parquet",
            ):
                self.assertTrue((output / filename).is_file(), filename)
            self.assertEqual(pd.read_csv(output / "segments.csv").applications.sum(), 1500)
            self.assertTrue(pd.read_csv(output / "policy.csv").approved.is_monotonic_increasing)
            with self.assertRaisesRegex(ValueError, "already exists"):
                run(None, output, seed=42, coverage=0.7, demo_size=1500)


if __name__ == "__main__":
    unittest.main()
