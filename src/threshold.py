"""Decision-threshold selection.

Thresholds are selected **only** from out-of-fold (OOF) predictions on the
training split.  Two criteria are supported:

* maximum F1
* minimum business cost (missed fraud amount + COST_REVIEW * false positives)

The test set is never an input to any function in this module.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src import config
from src.metrics import cost_breakdown


def _validate(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(y_score, dtype=float).ravel()
    if len(y) != len(scores):
        raise ValueError("y_true and y_score must have the same length")
    return y, scores


def _search_groups(y: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    """Groups of equal scores, ordered from the highest score down.

    A threshold equal to a group's score predicts every row in that group and
    all groups above it as positive.  Cumulative totals therefore correspond
    exactly to ``score >= threshold``.
    """
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    scores_sorted = scores[order]
    unique_neg, first_index = np.unique(-scores_sorted, return_index=True)
    thresholds = -unique_neg  # strictly descending unique scores
    ends = np.r_[first_index[1:], len(scores_sorted)]
    cum_tp = np.cumsum(y_sorted)[ends - 1]
    cum_fp = ends - cum_tp
    return {
        "order": order,
        "y_sorted": y_sorted,
        "ends": ends,
        "thresholds": thresholds,
        "cum_tp": cum_tp.astype(float),
        "cum_fp": cum_fp.astype(float),
    }


def select_threshold_f1(y_true: Any, y_score: Any) -> dict[str, float]:
    """Threshold that maximises F1 (ties prefer the higher threshold)."""
    y, scores = _validate(y_true, y_score)
    total_pos = float(y.sum())
    if total_pos <= 0:
        raise ValueError("Cannot select an F1 threshold without positive labels")
    groups = _search_groups(y, scores)
    tp = groups["cum_tp"]
    fp = groups["cum_fp"]
    predicted = tp + fp
    f1 = 2.0 * tp / (predicted + total_pos)
    index = int(np.argmax(f1))  # first maximum = highest threshold on ties
    precision = tp[index] / predicted[index] if predicted[index] > 0 else 0.0
    recall = tp[index] / total_pos
    return {
        "threshold": float(groups["thresholds"][index]),
        "f1": float(f1[index]),
        "precision": float(precision),
        "recall": float(recall),
        "size": "oof",
    }


def select_threshold_cost(
    y_true: Any,
    y_score: Any,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> dict[str, float]:
    """Threshold that minimises business cost (ties prefer higher threshold).

    The candidate set also contains "predict nothing" (threshold above the
    highest score), which can be optimal when review is expensive.
    """
    y, scores = _validate(y_true, y_score)
    total_pos = float(y.sum())
    groups = _search_groups(y, scores)
    tp = groups["cum_tp"]
    fp = groups["cum_fp"]
    order = groups["order"]
    ends = groups["ends"]
    if amounts is None:
        total_fraud_amount = total_pos * float(fallback_fn_cost)
        cum_amount_tp = tp * float(fallback_fn_cost)
    else:
        amount_array = np.asarray(amounts, dtype=float).ravel()
        if len(amount_array) != len(y):
            raise ValueError("amounts must have the same length as y_true")
        amounts_sorted = amount_array[order]
        total_fraud_amount = float(amount_array[y == 1].sum())
        cum_amount_tp = np.cumsum(amounts_sorted * groups["y_sorted"])[ends - 1]
        cum_amount_tp = np.asarray(cum_amount_tp, dtype=float) + 0.0
        total_fraud_amount = float(amount_array[y == 1].sum())
    costs = (total_fraud_amount - cum_amount_tp) + float(cost_review) * fp

    predict_none_threshold = float(np.nextafter(float(scores.max()), np.inf))
    thresholds = np.r_[predict_none_threshold, groups["thresholds"]]
    costs_all = np.r_[total_fraud_amount, costs]
    tp_all = np.r_[0.0, tp]
    fp_all = np.r_[0.0, fp]
    # np.argmin picks the first minimum: "predict nothing" wins ties, then the
    # higher threshold wins among equal-cost group thresholds.
    index = int(np.argmin(costs_all))
    predicted = tp_all[index] + fp_all[index]
    precision = tp_all[index] / predicted if predicted > 0 else 0.0
    recall = tp_all[index] / total_pos if total_pos > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": float(thresholds[index]),
        "cost": float(costs_all[index]),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "missed_fraud_amount": float(costs_all[index] - float(cost_review) * fp_all[index]),
        "review_cost": float(float(cost_review) * fp_all[index]),
        "n_false_positives": int(fp_all[index]),
        "n_false_negatives": int(total_pos - tp_all[index]),
        "cost_review": float(cost_review),
        "size": "oof",
    }


def apply_threshold(y_score: Any, threshold: float) -> np.ndarray:
    """Predict fraud when the score is greater than or equal to the threshold."""
    return (np.asarray(y_score, dtype=float).ravel() >= float(threshold)).astype(int)


def metrics_at_threshold(
    y_true: Any,
    y_score: Any,
    threshold: float,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> dict[str, float]:
    """Confusion counts, precision/recall/F1 and cost at one threshold."""
    y, scores = _validate(y_true, y_score)
    pred = apply_threshold(scores, threshold)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    breakdown = cost_breakdown(
        y, pred, amounts=amounts, cost_review=cost_review, fallback_fn_cost=fallback_fn_cost
    )
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "cost": float(breakdown["cost"]),
        "missed_fraud_amount": float(breakdown["missed_fraud_amount"]),
        "review_cost": float(breakdown["review_cost"]),
    }


def select_thresholds_for_models(
    oof_scores: dict[str, Any],
    y_true: Any,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> dict[str, Any]:
    """Select both thresholds for every model from its OOF scores."""
    result: dict[str, Any] = {}
    for model_name, scores in oof_scores.items():
        f1_choice = select_threshold_f1(y_true, scores)
        cost_choice = select_threshold_cost(
            y_true,
            scores,
            amounts=amounts,
            cost_review=cost_review,
            fallback_fn_cost=fallback_fn_cost,
        )
        result[model_name] = {
            "f1": f1_choice,
            "cost": cost_choice,
            "metrics_0_5": metrics_at_threshold(
                y_true,
                scores,
                0.5,
                amounts=amounts,
                cost_review=cost_review,
                fallback_fn_cost=fallback_fn_cost,
            ),
        }
    return result


def cost_sensitivity(
    y_true: Any,
    y_score: Any,
    amounts: Any | None = None,
    cost_reviews: tuple[float, ...] = config.SENSITIVITY_COST_REVIEWS,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
) -> dict[str, Any]:
    """Optimal cost and threshold for each COST_REVIEW in the sensitivity grid."""
    result = {
        "cost_reviews": [float(value) for value in cost_reviews],
        "results": {},
    }
    for review_cost in cost_reviews:
        choice = select_threshold_cost(
            y_true,
            y_score,
            amounts=amounts,
            cost_review=review_cost,
            fallback_fn_cost=fallback_fn_cost,
        )
        result["results"][str(float(review_cost))] = {
            "cost_review": float(review_cost),
            "threshold": choice["threshold"],
            "cost": choice["cost"],
            "missed_fraud_amount": choice["missed_fraud_amount"],
            "review_cost": choice["review_cost"],
            "n_false_positives": choice["n_false_positives"],
            "n_false_negatives": choice["n_false_negatives"],
            "precision": choice["precision"],
            "recall": choice["recall"],
            "f1": choice["f1"],
        }
    return result


def cost_curve_points(
    y_true: Any,
    y_score: Any,
    amounts: Any | None = None,
    cost_review: float = config.COST_REVIEW,
    fallback_fn_cost: float = config.FALLBACK_FN_COST,
    max_points: int = 200,
) -> list[dict[str, float]]:
    """Cost at a grid of thresholds for plotting (plus the optimum).

    When there are many unique scores the grid is quantile-based and always
    includes 0.5 and the cost-optimal threshold.
    """
    y, scores = _validate(y_true, y_score)
    positive = y == 1
    total_pos = float(y.sum())
    total_fraud_amount = (
        total_pos * float(fallback_fn_cost)
        if amounts is None
        else float(np.asarray(amounts, dtype=float)[positive].sum())
    )
    optimal = select_threshold_cost(
        y,
        scores,
        amounts=amounts,
        cost_review=cost_review,
        fallback_fn_cost=fallback_fn_cost,
    )
    unique = np.unique(scores)
    if len(unique) > max_points:
        quantiles = np.linspace(0, 1, max_points)
        candidate = np.unique(np.quantile(scores, quantiles))
    else:
        candidate = unique
    candidates = np.unique(
        np.r_[candidate, 0.5, optimal["threshold"]]
    )
    amounts_array = None if amounts is None else np.asarray(amounts, dtype=float).ravel()
    points = []
    for threshold in candidates:
        pred = apply_threshold(scores, threshold)
        breakdown = cost_breakdown(
            y,
            pred,
            amounts=amounts_array,
            cost_review=cost_review,
            fallback_fn_cost=fallback_fn_cost,
        )
        points.append(
            {
                "threshold": float(threshold),
                "cost": float(breakdown["cost"]),
                "missed_fraud_amount": float(breakdown["missed_fraud_amount"]),
                "review_cost": float(breakdown["review_cost"]),
                "n_false_positives": int(breakdown["n_false_positives"]),
                "n_false_negatives": int(breakdown["n_false_negatives"]),
            }
        )
    points.sort(key=lambda point: point["threshold"])
    return points


__all__ = [
    "select_threshold_f1",
    "select_threshold_cost",
    "apply_threshold",
    "metrics_at_threshold",
    "select_thresholds_for_models",
    "cost_sensitivity",
    "cost_curve_points",
]
