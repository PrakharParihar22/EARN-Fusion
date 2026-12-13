"""Evaluation, calibration, bootstrap significance, and selective-prediction utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc_bin = np.mean(y_true[mask])
            conf_bin = np.mean(probs[mask])
            ece += (np.sum(mask) / len(y_true)) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Return full classification, calibration, and confusion-matrix metrics."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    preds = (probs >= threshold).astype(int)
    n = int(len(y_true))
    if n == 0:
        return {"n": 0}
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")
    mcc = float(matthews_corrcoef(y_true, preds)) if len(np.unique(preds)) > 1 and len(np.unique(y_true)) > 1 else 0.0
    return {
        "n": n,
        "pos_rate": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(auc) if not np.isnan(auc) else float("nan"),
        "mcc": mcc,
        "brier": float(brier_score_loss(y_true, probs)),
        "ece": expected_calibration_error(y_true, probs, n_bins=10),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def format_p_value(raw_p: float, n_boot: int) -> tuple[float, str]:
    """Never emit exact 0.0000 for finite bootstrap draws; clamp string with < 1/n_boot bound."""
    floor = 1.0 / float(max(1, n_boot))
    if raw_p <= floor:
        label = "< 0.001" if n_boot >= 1000 else f"< {floor:.3f}"
        return float(floor), label
    return float(raw_p), f"{raw_p:.4f}"


def bootstrap_auc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    clusters: np.ndarray | None = None,
) -> dict:
    """Stratified or date-cluster bootstrap CI for ROC-AUC against H0: AUC = 0.5."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    obs_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    aucs = []
    if clusters is not None:
        uniq = np.unique(clusters)
        idx_by_c = [np.where(clusters == c)[0] for c in uniq]
        k = len(uniq)
        for _ in range(n_boot):
            pick = rng.integers(0, k, size=k)
            idx = np.concatenate([idx_by_c[i] for i in pick])
            if len(np.unique(y_true[idx])) < 2:
                continue
            aucs.append(roc_auc_score(y_true[idx], probs[idx]))
    else:
        n = len(y_true)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y_true[idx])) < 2:
                continue
            aucs.append(roc_auc_score(y_true[idx], probs[idx]))

    aucs_arr = np.asarray(aucs, dtype=float)
    if len(aucs_arr) == 0:
        return {"obs_auc": obs_auc, "boot_mean_auc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_bound": float("nan"), "p_str": "nan"}
    ci_lo, ci_hi = np.percentile(aucs_arr, [2.5, 97.5])
    centered = aucs_arr - np.mean(aucs_arr)
    obs_diff = obs_auc - 0.5
    raw_p = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    p_num, p_str = format_p_value(raw_p, len(aucs_arr))
    return {
        "obs_auc": obs_auc,
        "boot_mean_auc": float(np.mean(aucs_arr)),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_bound": p_num,
        "p_str": p_str,
        "n_valid_boot": int(len(aucs_arr)),
    }


def paired_auc_bootstrap(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Two-sided paired bootstrap test for ΔAUC = AUC(a) - AUC(b)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    pa = np.asarray(probs_a, dtype=float)
    pb = np.asarray(probs_b, dtype=float)
    n = len(y_true)
    obs_diff = float(roc_auc_score(y_true, pa) - roc_auc_score(y_true, pb)) if len(np.unique(y_true)) > 1 else float("nan")
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], pa[idx]) - roc_auc_score(y_true[idx], pb[idx]))
    d_arr = np.asarray(diffs, dtype=float)
    if len(d_arr) == 0:
        return {"delta_auc": obs_diff, "ci_lo": float("nan"), "ci_hi": float("nan"), "p_str": "nan"}
    ci_lo, ci_hi = np.percentile(d_arr, [2.5, 97.5])
    centered = d_arr - np.mean(d_arr)
    raw_p = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    p_num, p_str = format_p_value(raw_p, len(d_arr))
    return {
        "delta_auc": obs_diff,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_bound": p_num,
        "p_str": p_str,
    }


def selective_curve_validation_calibrated(
    y_test: np.ndarray,
    probs_test: np.ndarray,
    probs_val: np.ndarray,
    coverages: list[float] | None = None,
) -> list[dict]:
    """Compute validation-calibrated selective prediction curve with actual test coverage."""
    if coverages is None:
        coverages = [1.0, 0.50, 0.25, 0.15]
    if len(probs_val) == 0:
        raise ValueError("Empty validation predictions for calibration.")
    if len(y_test) == 0 or len(y_test) != len(probs_test):
        raise ValueError("Invalid test arrays for selective evaluation.")
    if not np.all(np.isfinite(probs_val)) or not np.all(np.isfinite(probs_test)):
        raise ValueError("Non-finite prediction probabilities detected.")

    val_conf = np.abs(probs_val - 0.5)
    test_conf = np.abs(probs_test - 0.5)
    rows = []
    for cov in coverages:
        thresh = -np.inf if cov >= 1.0 else float(np.quantile(val_conf, 1.0 - cov))
        sel = test_conf >= thresh
        n_sel = int(sel.sum())
        if n_sel == 0:
            rows.append({
                "requested_coverage": cov,
                "calibration_threshold": float(thresh),
                "actual_test_coverage": 0.0,
                "n": 0,
                "accuracy": float("nan"),
                "balanced_accuracy": float("nan"),
                "roc_auc": float("nan"),
                "mcc": 0.0,
                "brier": float("nan"),
                "ece": float("nan"),
            })
        else:
            m = compute_classification_metrics(y_test[sel], probs_test[sel])
            rows.append({
                "requested_coverage": cov,
                "calibration_threshold": float(thresh),
                "actual_test_coverage": float(sel.mean()),
                **m,
            })
    return rows
