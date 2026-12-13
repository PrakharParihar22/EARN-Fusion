"""Unit and leakage-prevention tests for final_research/src modules."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from data_utils import (  # noqa: E402
    assert_chronological_split_integrity,
    compute_pead_purge_masks,
    compute_pit_xbrl_features,
    train_only_impute_and_scale,
)
from earn_fusion import (  # noqa: E402
    EARNFusionClassifier,
    counterfactual_consistency_loss,
)
from metrics import (  # noqa: E402
    bootstrap_auc_ci,
    compute_classification_metrics,
    format_p_value,
    selective_curve_validation_calibrated,
)


class TestDataAndLeakage(unittest.TestCase):
    def test_chronological_split_integrity_catches_leakage(self):
        clean_df = pd.DataFrame({
            "filing_date": ["2018-11-01", "2019-05-01", "2020-02-01"],
            "split": ["train", "validation", "test"],
        })
        assert_chronological_split_integrity(clean_df)

        leaky_df = pd.DataFrame({
            "filing_date": ["2019-02-01", "2019-05-01", "2020-02-01"],
            "split": ["train", "validation", "test"],
        })
        with self.assertRaises(AssertionError):
            assert_chronological_split_integrity(leaky_df)

    def test_pead_boundary_purge_removes_only_crossing_rows(self):
        df = pd.DataFrame({
            "split": ["train", "train", "validation", "validation", "test"],
            "pead_target_end_date": [
                "2018-12-20",  # safe train
                "2019-01-03",  # crosses train->val
                "2019-12-20",  # safe val
                "2020-01-02",  # crosses val->test
                "2020-05-01",  # test
            ],
        })
        keep, stats = compute_pead_purge_masks(df)
        self.assertEqual(stats["train_crossings_purged"], 1)
        self.assertEqual(stats["val_crossings_purged"], 1)
        self.assertListEqual(keep.tolist(), [True, False, True, False, True])

    def test_pit_net_margin_requires_matched_period_and_filed_before_cutoff(self):
        # Net income has Q2 (2018-06-30) and Q1 (2018-03-31); Rev only has Q1 prior to cutoff,
        # and Q2 Rev is filed AFTER cutoff. Must match Q1/Q1, not mix Q2 NI with Q1 Rev.
        ni_df = pd.DataFrame({
            "period_end": pd.to_datetime(["2018-03-31", "2018-06-30"]),
            "filed_date": pd.to_datetime(["2018-05-01", "2018-08-01"]),
            "val": [1_000_000.0, 9_000_000.0],
        })
        rev_df = pd.DataFrame({
            "period_end": pd.to_datetime(["2018-03-31", "2018-06-30"]),
            "filed_date": pd.to_datetime(["2018-05-01", "2018-08-15"]),
            "val": [10_000_000.0, 20_000_000.0],
        })
        xbrl = {("TEST", "ni"): ni_df, ("TEST", "rev"): rev_df}
        res = compute_pit_xbrl_features(xbrl, "TEST", pd.Timestamp("2018-08-10"))
        self.assertAlmostEqual(res["pit_net_margin"], 0.10, places=6)

    def test_train_only_impute_and_scale_ignores_test_outliers(self):
        X = np.array([[1.0, np.nan], [3.0, 10.0], [1000.0, 1000.0]], dtype=np.float32)
        tr = np.array([True, True, False])
        Xs, meds, mean, std = train_only_impute_and_scale(X, tr)
        self.assertAlmostEqual(float(meds[0]), 2.0, places=5)
        self.assertAlmostEqual(float(meds[1]), 10.0, places=5)
        self.assertAlmostEqual(float(Xs[:2, 0].mean()), 0.0, places=5)


class TestModelAndMetrics(unittest.TestCase):
    def test_earn_fusion_variants_and_cf_loss_shapes(self):
        B = 8
        txt = torch.randn(B, 768)
        txt_cf = txt + 0.01 * torch.randn(B, 768)
        meta = torch.randn(B, 4)
        seq = torch.randn(B, 20, 4)
        tab = torch.randn(B, 12)
        exp = torch.randn(B, 7)
        rep = torch.randn(B, 3)
        avail = torch.zeros(B, 1)
        ctx = torch.randn(B, 6)

        for cfg in [
            dict(use_text=True, use_market=False, use_earn=False),
            dict(use_text=False, use_market=True, use_earn=False),
            dict(use_text=False, use_market=False, use_earn=True),
            dict(use_text=True, use_market=True, use_earn=False, fusion_mode="concat"),
            dict(use_text=True, use_market=True, use_earn=True, fusion_mode="concat"),
            dict(use_text=True, use_market=True, use_earn=True, fusion_mode="gated"),
        ]:
            model = EARNFusionClassifier(**cfg)
            logits, gates = model(txt, meta, seq, tab, exp, rep, avail, ctx, return_details=True)
            self.assertEqual(logits.shape, (B,))
            if cfg.get("fusion_mode") == "gated" and (int(cfg["use_text"]) + int(cfg["use_market"]) + int(cfg["use_earn"]) > 1):
                self.assertIsNotNone(gates)
                self.assertTrue(torch.allclose(gates.sum(dim=-1), torch.ones(B), atol=1e-5))

        m_full = EARNFusionClassifier(use_text=True, use_market=True, use_earn=True, fusion_mode="gated")
        l1 = m_full(txt, meta, seq, tab, exp, rep, avail, ctx)
        l2 = m_full(txt_cf, meta, seq, tab, exp, rep, avail, ctx)
        cf_loss = counterfactual_consistency_loss(l1, l2)
        self.assertGreaterEqual(float(cf_loss.item()), 0.0)

    def test_validation_calibrated_curve_never_uses_test_quantiles(self):
        y_te = np.array([0, 1, 0, 1, 1, 0])
        p_val = np.array([0.51, 0.52, 0.53, 0.49])  # max val conf = 0.03
        p_te = np.array([0.90, 0.85, 0.10, 0.95, 0.80, 0.20])  # all te conf >= 0.30
        rows = selective_curve_validation_calibrated(y_te, p_te, p_val, coverages=[1.0, 0.25])
        row_25 = [r for r in rows if r["requested_coverage"] == 0.25][0]
        # Threshold calibrated from p_val selects all 6 high-confidence test cases (not constrained to 25% of test!)
        self.assertEqual(row_25["n"], 6)
        self.assertAlmostEqual(row_25["actual_test_coverage"], 1.0, places=6)

    def test_format_p_value_never_emits_zero(self):
        p_num, p_str = format_p_value(0.0, 3000)
        self.assertEqual(p_str, "< 0.001")
        self.assertGreater(p_num, 0.0)


if __name__ == "__main__":
    unittest.main()
