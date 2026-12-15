"""Metrics and the business cost function.

The primary ranking metric is PR-AUC (``average_precision_score``).  ROC-AUC
is reported only for comparison.  The business cost is defined as

    cost = sum(Amount of missed frauds) + COST_REVIEW * (#false positives)

If the dataset has no ``Amount`` column, missed frauds cost a fixed
``FALLBACK_FN_COST`` each instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

from src import config


def _as_binary(y: Any) -> np.ndarray:
    return np.asarray(y).astype(int).ravel()


def pr_auc(y_true: Any, y_score: Any) -> float:
    """Average precision (area under the precision-recall curve)."""
    return float(average_precision_score(_as_binary(y_true), np.asarray(y_score).ravel()))


def roc_auc(y_true: Any, y_score: Any) -> float:
    """ROC-AUC, reported only as a secondary comparison metric."""
    y = _as_binary(y_true)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(y_score).ravel()))


def recall_at_precision(
    y_true: Any,
    y_score: Any,
    min_precision: float = config.MIN_PRECISION_FOR_RECALL,
) -> float:
    """Largest recall achievable while precision stays at least ``min_precision``.

    The operating point is chosen on the precision-recall curve of the given
    predictions, independently of any fixed threshold.
    """
    y = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=float).ravel()
    precision, recall, _ = precision_recall_curve(y, scores)
    mask = precision >= min_precision
    if not np.any(mask):
        return 0.0
    return float(np.max(recall[mask]))


def _safe_division(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _confusion_from_pred(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def cost_breakdown(
    y_true: Any,
    y_pred: Any,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> dict[str, float]:
    """Break the business cost into its missed-fraud and review components."""
    y = _as_binary(y_true)
    pred = _as_binary(y_pred)
    if len(y) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    counts = _confusion_from_pred(y, pred)
    if amounts is None:
        missed_amount = float(counts["fn"] * fallback_fn_cost)
        amount_source = "fallback"
    else:
        amount_array = np.asarray(amounts, dtype=float).ravel()
        if len(amount_array) != len(y):
            raise ValueError("amounts must have the same length as y_true")
        missed_amount = float(amount_array[(y == 1) & (pred == 0)].sum())
        amount_source = "Amount"
    review_cost = float(counts["fp"] * cost_review)
    return {
        "cost": float(missed_amount + review_cost),
        "missed_fraud_amount": missed_amount,
        "review_cost": review_cost,
        "n_false_negatives": counts["fn"],
        "n_false_positives": counts["fp"],
        "cost_review": float(cost_review),
        "amount_source": amount_source,
    }


def fraud_cost(
    y_true: Any,
    y_pred: Any,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> float:
    """Business cost: missed fraud amount + COST_REVIEW * false positives."""
    return float(
        cost_breakdown(
            y_true, y_pred, amounts=amounts, cost_review=cost_review, fallback_fn_cost=fallback_fn_cost
        )["cost"]
    )


def cost_curve(
    y_true: Any,
    y_score: Any,
    thresholds: Any,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> list[dict[str, float]]:
    """Cost at every supplied decision threshold."""
    y = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=float).ravel()
    result = []
    for threshold in np.asarray(thresholds, dtype=float).ravel():
        pred = (scores >= threshold).astype(int)
        breakdown = cost_breakdown(
            y, pred, amounts=amounts, cost_review=cost_review, fallback_fn_cost=fallback_fn_cost
        )
        result.append({"threshold": float(threshold), **breakdown})
    return result


def compute_metrics(
    y_true: Any,
    y_score: Any,
    threshold: float = 0.5,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> dict[str, float]:
    """All headline metrics for one set of predictions at a fixed threshold."""
    y = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=float).ravel()
    pred = (scores >= threshold).astype(int)
    counts = _confusion_from_pred(y, pred)
    precision = _safe_division(counts["tp"], counts["tp"] + counts["fp"])
    recall = _safe_division(counts["tp"], counts["tp"] + counts["fn"])
    f1 = _safe_division(2 * precision * recall, precision + recall)
    cost = cost_breakdown(
        y, pred, amounts=amounts, cost_review=cost_review, fallback_fn_cost=fallback_fn_cost
    )
    return {
        "threshold": float(threshold),
        "pr_auc": pr_auc(y, scores),
        "roc_auc": roc_auc(y, scores),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "recall_at_precision_90": recall_at_precision(y, scores),
        "brier_score": float(brier_score_loss(y, scores)) if len(y) else float("nan"),
        "cost": float(cost["cost"]),
        "missed_fraud_amount": float(cost["missed_fraud_amount"]),
        "review_cost": float(cost["review_cost"]),
        "n_false_negatives": counts["fn"],
        "n_false_positives": counts["fp"],
        "n_true_positives": counts["tp"],
        "n_true_negatives": counts["tn"],
    }


def bootstrap_pr_auc(
    y_true: Any,
    y_score: Any,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_STATE,
    confidence: float = config.BOOTSTRAP_CONFIDENCE,
) -> dict[str, float]:
    """Bootstrap confidence interval for PR-AUC (percentile method).

    Resamples that contain only one class are skipped because average
    precision is undefined there.  The point estimate always uses the full
    data.
    """
    y = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=float).ravel()
    if len(y) != len(scores):
        raise ValueError("y_true and y_score must have the same length")
    if len(y) == 0:
        raise ValueError("Cannot bootstrap an empty sample")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    n_positives = int(y.sum())
    if n_positives == 0 or n_positives == len(y):
        # average_precision_score is undefined (and warns) for a single class.
        point = float("nan")
    else:
        point = float(average_precision_score(y, scores))
    rng = np.random.default_rng(seed)
    n = len(y)
    values: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y_sample = y[idx]
        positives = int(y_sample.sum())
        if positives == 0 or positives == n:
            continue
        values.append(float(average_precision_score(y_sample, scores[idx])))
    if not values:
        return {
            "pr_auc": float(point),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "bootstrap_mean": float("nan"),
            "n_resamples": int(n_resamples),
            "n_valid": 0,
            "seed": int(seed),
            "confidence": float(confidence),
        }
    alpha = 1.0 - confidence
    lower, upper = np.percentile(values, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "pr_auc": float(point),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_mean": float(np.mean(values)),
        "n_resamples": int(n_resamples),
        "n_valid": int(len(values)),
        "seed": int(seed),
        "confidence": float(confidence),
    }


__all__ = [
    "pr_auc",
    "roc_auc",
    "recall_at_precision",
    "cost_breakdown",
    "fraud_cost",
    "cost_curve",
    "compute_metrics",
    "bootstrap_pr_auc",
]
