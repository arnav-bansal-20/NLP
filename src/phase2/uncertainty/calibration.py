"""Uncertainty estimation, temperature scaling, ECE, and Brier score."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy import optimize


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return round(float(ece), 5)


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[y_true]
    return round(float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))), 5)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    def _nll(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        probs = softmax_np(val_logits, temperature=t)
        p_true = np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = optimize.minimize(_nll, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return round(float(res.x[0]), 4)


def evaluate_uncertainty_and_calibration(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    conf_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Evaluate raw vs temperature-scaled calibration, entropy, and abstention accuracy."""
    raw_probs = softmax_np(test_logits, temperature=1.0)
    temp = fit_temperature_scaling(val_logits, val_labels)
    cal_probs = softmax_np(test_logits, temperature=temp)

    max_conf = np.max(cal_probs, axis=1)
    preds = np.argmax(cal_probs, axis=1)
    entropy = -np.sum(cal_probs * np.log(np.clip(cal_probs, 1e-12, 1.0)), axis=1)

    accepted = max_conf >= conf_threshold
    abstention_rate = float(1.0 - np.mean(accepted))
    acc_on_accepted = float(np.mean(preds[accepted] == test_labels[accepted])) if np.any(accepted) else 0.0

    return {
        "fitted_temperature": temp,
        "ece_before_scaling": compute_ece(raw_probs, test_labels),
        "ece_after_scaling": compute_ece(cal_probs, test_labels),
        "brier_before_scaling": compute_brier_score(raw_probs, test_labels),
        "brier_after_scaling": compute_brier_score(cal_probs, test_labels),
        "mean_predictive_entropy": round(float(np.mean(entropy)), 4),
        "abstention_threshold": conf_threshold,
        "abstention_rate_pct": round(abstention_rate * 100.0, 2),
        "accuracy_on_accepted": round(acc_on_accepted, 4),
    }
