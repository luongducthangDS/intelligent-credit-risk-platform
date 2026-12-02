"""Protect the UCI specific data contract and month mapping."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from credit_risk.uci import UCI_FEATURES, load_uci_mart, uci_segment_summary


class UciDataTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / "credit-card-clients.csv"
        data = {"ID": 1, "Y": 1, "X1": 100}
        data.update({f"X{i}": value for i, value in enumerate([2, 0, -2, 0, 1, -1], start=6)})
        data.update({f"X{i}": value for i, value in enumerate([80, 30, 20, 10, -10, 10], start=12)})
        data.update({f"X{i}": 5 for i in range(18, 24)})
        self.data = data

    def test_month_order_six_to_one_and_billing_ratios(self):
        pd.DataFrame([self.data]).to_csv(self.source, index=False)
        mart, quality = load_uci_mart(self.source)
        record = mart.iloc[0]
        self.assertEqual(quality["source_rows"]["normalized_monthly_rows"], 6)
        self.assertEqual(record.latest_delay_months, 2)
        self.assertEqual(record.months_with_delay, 2)
        self.assertEqual(record.exposure_proxy, 80)
        self.assertAlmostEqual(record.latest_utilization, 0.8)
        self.assertAlmostEqual(record.utilization_change, 0.7)
        self.assertAlmostEqual(record.payment_to_total_bills, 30 / 150)
        self.assertEqual(uci_segment_summary(mart).events.sum(), 1)
        self.assertNotIn("target", UCI_FEATURES)
        self.assertNotIn("application_id", UCI_FEATURES)

    def test_duplicate_card_client_is_rejected(self):
        pd.DataFrame([self.data, self.data]).to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "distinct IDs=1"):
            load_uci_mart(self.source)
