"""Verification tests for PIT-corrected PEAD dataset, retrained models, and preserved baselines."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "final_research"
SRC_DIR = FR / "src"
sys.path.insert(0, str(SRC_DIR))

from live_inference import EARNFusionEngine  # noqa: E402


class TestPitPeadCorrection(unittest.TestCase):
    def test_exact_93_masked_and_303_preserved(self):
        orig_df = pd.read_csv(FR / "results" / "earn_fusion_events_table.csv")
        pit_df = pd.read_csv(FR / "results_pit_pead" / "earn_fusion_events_table.csv")

        self.assertEqual(len(orig_df), 1773)
        self.assertEqual(len(pit_df), 1773)
        self.assertEqual(int(orig_df["post_xbrl_avail"].sum()), 396)
        self.assertEqual(int(pit_df["post_xbrl_avail"].sum()), 303)

        masked = (orig_df["post_xbrl_avail"] == 1.0) & (pit_df["post_xbrl_avail"] == 0.0)
        self.assertEqual(int(masked.sum()), 93)
        self.assertDictEqual(
            pit_df.loc[masked, "split"].value_counts().to_dict(),
            {"train": 62, "validation": 17, "test": 14},
        )
        self.assertTrue(pit_df.loc[masked, "post_xbrl_eps"].isna().all())

        # Verify all other columns/markets/targets remain identical across all 1,773 events
        for col in ["symbol", "filing_date", "react_close_date", "imm_return", "imm_big_mover", "pead_5d_direction", "pit_eps_expected_srw"]:
            if pd.api.types.is_numeric_dtype(orig_df[col]):
                self.assertTrue(np.allclose(orig_df[col].fillna(-9999), pit_df[col].fillna(-9999)))
            else:
                self.assertTrue((orig_df[col].astype(str) == pit_df[col].astype(str)).all())

    def test_unaffected_horizons_and_baselines_unchanged(self):
        orig_sum = pd.read_csv(FR / "results" / "earn_fusion_summary_comparison.csv")
        pit_sum = pd.read_csv(FR / "results_pit_pead" / "earn_fusion_summary_comparison.csv")

        self.assertEqual(len(orig_sum), 36)
        self.assertEqual(len(pit_sum), 36)

        affected_pead = {
            "5_EARN_Only",
            "6_FinBERT_LSTM_EARN_Concat",
            "8_Full_No_CF_Consistency",
            "9_Full_With_CF_Consistency",
        }
        unaffected = ~((orig_sum["target"] == "PEAD_5d_Direction") & (orig_sum["model"].isin(affected_pead)))
        for col in ["acc_mean", "f1_mean", "auc_mean", "mcc_mean", "brier_mean", "ece_mean"]:
            self.assertTrue(
                np.allclose(orig_sum.loc[unaffected, col], pit_sum.loc[unaffected, col], atol=1e-9),
                msg=f"Unaffected rows drifted in column {col}",
            )

    def test_retrained_checkpoints_and_live_inference_use_pit_pead(self):
        for m in [
            "5_EARN_Only",
            "6_FinBERT_LSTM_EARN_Concat",
            "8_Full_No_CF_Consistency",
            "9_Full_With_CF_Consistency",
        ]:
            p = FR / "models_pit_pead" / f"PEAD_5d_Direction_{m}_seed42.pt"
            self.assertTrue(p.exists(), msg=f"Missing retrained checkpoint: {p}")

        eng = EARNFusionEngine()
        self.assertEqual(eng.res_dir, FR / "results_pit_pead")
        self.assertEqual(int(eng.df["post_xbrl_avail"].sum()), 303)
        # Verify an example test event from the 93 leaked set (idx=151 AVGO 2020-03-13 17:12 ET) has masked XBRL
        feats = eng.get_event_features(151)
        expected_srw = feats["expectation"]["pit_eps_expected_srw"] or 0.0
        self.assertAlmostEqual(feats["reported"]["post_xbrl_surprise"], 0.0 - expected_srw, places=5)


if __name__ == "__main__":
    unittest.main()
