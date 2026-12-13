"""Quality-control integration tests (Section 13): historical preservation, CSV schema,
zero p=0.0000 strings, and independent metric recalculation against predictions.
"""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
FR_RES = ROOT / "final_research" / "results"
STEP30 = ROOT / "EARN_FinData_Starter" / "outputs" / "step30"
T1_RES = ROOT / "Financial-News-Semantic-Audit" / "results"
T1_SEM = ROOT / "Financial-News-Semantic-Audit" / "semantic_audit"


class TestQualityControl(unittest.TestCase):
    def test_preserved_historical_artifacts_exist(self):
        self.assertTrue((STEP30 / "scaled_and_selective_accuracy.csv").exists())
        self.assertTrue((STEP30 / "scaled_and_selective_accuracy_VALIDATION_CALIBRATED.csv").exists())
        self.assertTrue((T1_RES / "rolling_bootstrap_significance.csv").exists())
        self.assertTrue((T1_SEM / "matched_paraphrase_controls.csv").exists())
        self.assertTrue((T1_SEM / "distance_matched_semantic_results.csv").exists())

    def test_step30_clean_v2_outputs_valid(self):
        p = STEP30 / "scaled_and_selective_accuracy_CLEAN_1TO1.csv"
        if not p.exists():
            self.skipTest("Run step30_validation_calibrated_v2.py first.")
        df = pd.read_csv(p)
        for col in ["coverage", "calibration_threshold", "actual_test_coverage", "n_selected", "accuracy", "roc_auc", "brier", "ece"]:
            self.assertIn(col, df.columns)
        self.assertTrue((df["actual_test_coverage"] >= 0.0).all() and (df["actual_test_coverage"] <= 1.0).all())
        full = df[df["coverage"] == 1.0]
        self.assertTrue((full["actual_test_coverage"] == 1.0).all())

    def test_track2_dataset_has_no_sequence_or_duplicate_leakage(self):
        ev_p = FR_RES / "earn_fusion_events_table.csv"
        npz_p = FR_RES / "earn_fusion_dataset.npz"
        if not ev_p.exists() or not npz_p.exists():
            self.skipTest("Run 02_build_track2_counterfactuals_and_dataset.py first.")
        df = pd.read_csv(ev_p)
        npz = np.load(npz_p)
        self.assertEqual(df.duplicated(["symbol", "filing_date"]).sum(), 0)
        imm_ret = df["imm_return"].to_numpy()
        pre_last_ret = npz["X_mkt_seq"][:, -1, 0]
        corr_pre = float(np.corrcoef(pre_last_ret, imm_ret)[0, 1])
        self.assertLess(abs(corr_pre), 0.25, f"Pre-sequence leaked immediate return: r={corr_pre:.4f}")
        post_last_ret = npz["X_mkt_seq_post"][:, -1, 0]
        corr_post = float(np.corrcoef(post_last_ret, imm_ret)[0, 1])
        self.assertGreater(corr_post, 0.90)

    def test_earn_fusion_outputs_and_recalculation(self):
        sum_p = FR_RES / "earn_fusion_summary_comparison.csv"
        pred_p = FR_RES / "earn_fusion_bigmover_test_predictions.csv"
        if not sum_p.exists() or not pred_p.exists():
            self.skipTest("Run 03_train_and_evaluate_earn_fusion.py first.")
        sum_df = pd.read_csv(sum_p)
        self.assertFalse((sum_df["p_vs_0_5"].astype(str) == "0.0000").any())
        self.assertEqual(sum_df["target"].nunique(), 4)
        self.assertEqual(sum_df["model"].nunique(), 9)

        preds = pd.read_csv(pred_p)
        y_true = preds["y_true"].to_numpy()
        recalc_auc = roc_auc_score(y_true, preds["prob_earn_full_cf"].to_numpy())
        recalc_acc = accuracy_score(y_true, (preds["prob_earn_full_cf"].to_numpy() >= 0.5).astype(int))
        row = sum_df[(sum_df["target"] == "Immediate_BigMover_Volatility") & (sum_df["model"] == "9_Full_With_CF_Consistency")].iloc[0]
        self.assertAlmostEqual(recalc_auc, float(row["ens_auc"]), places=5)
        self.assertAlmostEqual(recalc_acc, float(row["ens_acc"]), places=5)


if __name__ == "__main__":
    unittest.main()
