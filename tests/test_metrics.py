"""Metric, business cost, and bootstrap confidence interval tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src import config
from src.metrics import (
    bootstrap_pr_auc,
    compute_metrics,
    cost_breakdown,
    cost_curve,
    fraud_cost,
    pr_auc,
    recall_at_precision,
    roc_auc,
)


def test_pr_auc_hand_computed():
    # Positives at ranks 1 and 3: (1/1 + 2/3) / 2 = 5/6.
    y_true = [1, 0, 1, 0]
    y_score = [0.9, 0.8, 0.7, 0.6]
    assert pr_auc(y_true, y_score) == pytest.approx(5.0 / 6.0)
    assert pr_auc(y_true, y_score) == pytest.approx(average_precision_score(y_true, y_score))


def test_pr_auc_perfect_ranking():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.9, 0.8]
    assert pr_auc(y_true, y_score) == pytest.approx(1.0)
    assert roc_auc(y_true, y_score) == pytest.approx(1.0)


def test_recall_at_precision_hand_computed():
    # At threshold 0.9: precision 1, recall 1/3.  No point reaches precision
    # >= 0.9 with higher recall.
    y_true = [1, 0, 1, 1]
    y_score = [0.9, 0.8, 0.7, 0.6]
    assert recall_at_precision(y_true, y_score, min_precision=0.90) == pytest.approx(1.0 / 3.0)
    assert recall_at_precision(y_true, y_score, min_precision=0.6) == pytest.approx(1.0)


def test_cost_hand_computed_with_amounts():
    # Missed fraud (idx 3, Amount 200) + one FP (idx 2) * 10 = 210.
    y_true = [1, 0, 0, 1]
    y_pred = [1, 0, 1, 0]
    amounts = [100.0, 20.0, 30.0, 200.0]
    assert fraud_cost(y_true, y_pred, amounts, cost_review=10) == pytest.approx(210.0)
    breakdown = cost_breakdown(y_true, y_pred, amounts, cost_review=10)
    assert breakdown["missed_fraud_amount"] == pytest.approx(200.0)
    assert breakdown["review_cost"] == pytest.approx(10.0)
    assert breakdown["n_false_positives"] == 1
    assert breakdown["n_false_negatives"] == 1
    assert breakdown["amount_source"] == "Amount"


def test_cost_without_amount_uses_fallback_fn_cost():
    # Two missed frauds * 500 + three FP * 10 = 1030.
    y_true = [1, 1, 0, 0, 0, 0, 1]
    y_pred = [0, 0, 1, 1, 1, 0, 1]
    assert fraud_cost(y_true, y_pred, amounts=None) == pytest.approx(2 * 500.0 + 3 * 10.0)
    assert fraud_cost(y_true, y_pred, amounts=None, cost_review=25) == pytest.approx(1075.0)


def test_cost_sensitivity_hand_computed():
    y_true = [1, 0, 0, 1]
    y_pred = [1, 0, 1, 0]
    amounts = [100.0, 20.0, 30.0, 200.0]
    for review_cost in [5, 10, 25, 50]:
        expected = 200.0 + review_cost * 1
        assert fraud_cost(y_true, y_pred, amounts, cost_review=review_cost) == pytest.approx(expected)
    assert config.SENSITIVITY_COST_REVIEWS == (5, 10, 25, 50)


def test_cost_curve_contains_breakdowns():
    y_true = [1, 0, 1]
    y_score = [0.9, 0.7, 0.2]
    amounts = [50.0, 10.0, 70.0]
    curve = cost_curve(y_true, y_score, [0.95, 0.8, 0.5, 0.2], amounts, cost_review=10)
    # 0.95 -> all missed: 120.  0.8 -> only the first (correct) is predicted,
    # so the missed fraud costs 70.  0.5 -> one FP, miss 70 -> 80.
    # 0.2 -> everything predicted: one FP, no misses -> 10.
    assert [round(point["cost"], 4) for point in curve] == [120.0, 70.0, 80.0, 10.0]


def test_compute_metrics_hand_example():
    y_true = [1, 0, 0, 1]
    y_score = [0.9, 0.2, 0.7, 0.4]
    amounts = [100.0, 20.0, 30.0, 200.0]
    metrics = compute_metrics(y_true, y_score, threshold=0.5, amounts=amounts, cost_review=10)
    assert metrics["n_true_positives"] == 1
    assert metrics["n_false_positives"] == 1
    assert metrics["n_false_negatives"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["cost"] == pytest.approx(200.0 + 10.0)
    assert metrics["pr_auc"] == pytest.approx(average_precision_score(y_true, y_score))


def test_bootstrap_is_reproducible_and_bounded():
    rng = np.random.default_rng(0)
    y_true = (rng.random(200) < 0.2).astype(int)
    y_true[:5] = 1
    y_score = rng.random(200) + y_true * 0.3
    first = bootstrap_pr_auc(y_true, y_score, n_resamples=100, seed=42)
    second = bootstrap_pr_auc(y_true, y_score, n_resamples=100, seed=42)
    assert first == second
    assert first["n_valid"] == 100
    assert 0.0 <= first["ci_lower"] <= first["ci_upper"] <= 1.0
    assert first["pr_auc"] == pytest.approx(average_precision_score(y_true, y_score))


def test_bootstrap_matches_independent_loop():
    # Fixed seed -> the resample sequence is fully determined.
    y_true = np.array([0, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    y_score = np.array([0.1, 0.4, 0.8, 0.2, 0.7, 0.3, 0.05, 0.6, 0.9, 0.35])
    n_resamples, seed = 25, 7
    result = bootstrap_pr_auc(y_true, y_score, n_resamples=n_resamples, seed=seed)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        ys = y_true[idx]
        if ys.sum() in (0, len(ys)):
            continue
        values.append(average_precision_score(ys, y_score[idx]))
    lower, upper = np.percentile(values, [2.5, 97.5])
    assert result["ci_lower"] == pytest.approx(lower)
    assert result["ci_upper"] == pytest.approx(upper)
    assert result["bootstrap_mean"] == pytest.approx(np.mean(values))


def test_bootstrap_hand_checkable_perfect_separation():
    # Positives always rank above negatives, so every valid resample has AP=1.
    y_true = [1, 1, 0, 0]
    y_score = [0.9, 0.8, 0.2, 0.1]
    result = bootstrap_pr_auc(y_true, y_score, n_resamples=200, seed=0)
    assert result["n_valid"] > 0
    assert result["ci_lower"] == pytest.approx(1.0)
    assert result["ci_upper"] == pytest.approx(1.0)
    assert result["bootstrap_mean"] == pytest.approx(1.0)


def test_bootstrap_input_validation():
    with pytest.raises(ValueError):
        bootstrap_pr_auc([], [])
    with pytest.raises(ValueError):
        bootstrap_pr_auc([0, 1], [0.1])
    with pytest.raises(ValueError):
        bootstrap_pr_auc([0, 1], [0.1, 0.9], confidence=1.5)
    result = bootstrap_pr_auc([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4], n_resamples=5, seed=1)
    assert result["n_valid"] == 0
    assert math.isnan(result["ci_lower"])
