"""Error analysis: missed frauds, false positives and feature importance."""

from __future__ import annotations

from typing import Any

import numpy as np


def _arrays(y_true: Any, y_score: Any):
    y = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(y_score, dtype=float).ravel()
    if len(y) != len(scores):
        raise ValueError("y_true and y_score must have the same length")
    return y, scores


def _hour_of_day(times: Any) -> np.ndarray | None:
    if times is None:
        return None
    time_array = np.asarray(times, dtype=float).ravel()
    if len(time_array) == 0:
        return None
    return ((time_array // 3600.0) % 24.0).astype(int)


def _amount_summary(amounts: np.ndarray | None, mask: np.ndarray) -> dict[str, float] | None:
    if amounts is None:
        return None
    values = amounts[mask]
    if len(values) == 0:
        return {"count": 0, "sum": 0.0, "mean": None, "median": None}
    return {
        "count": int(len(values)),
        "sum": float(values.sum()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
    }


def missed_fraud_profile(
    y_true: Any,
    y_score: Any,
    threshold: float,
    amounts: Any | None = None,
    times: Any | None = None,
) -> dict[str, Any]:
    """Profile of frauds that the model misses at ``threshold``."""
    y, scores = _arrays(y_true, y_score)
    pred = (scores >= float(threshold)).astype(int)
    missed = (y == 1) & (pred == 0)
    caught = (y == 1) & (pred == 1)
    amount_array = None if amounts is None else np.asarray(amounts, dtype=float).ravel()
    hours = _hour_of_day(times)
    if amount_array is not None and len(amount_array) != len(y):
        raise ValueError("amounts must have the same length as y_true")

    missed_hour_hist: dict[str, int] | None = None
    if hours is not None:
        missed_hour_hist = {
            str(hour): int(count) for hour, count in zip(*np.unique(hours[missed], return_counts=True))
        }
    all_fraud_hour_hist: dict[str, int] | None = None
    if hours is not None:
        all_fraud_hour_hist = {
            str(hour): int(count)
            for hour, count in zip(
                *np.unique(hours[y == 1], return_counts=True)
            )
        }
    missed_amount = None if amount_array is None else float(amount_array[missed].sum())
    caught_amount = None if amount_array is None else float(amount_array[caught].sum())
    total_fraud_amount = None if amount_array is None else float(amount_array[y == 1].sum())
    return {
        "threshold": float(threshold),
        "n_frauds": int((y == 1).sum()),
        "n_missed_frauds": int(missed.sum()),
        "n_caught_frauds": int(caught.sum()),
        "missed_rate": float(missed.sum() / max(int((y == 1).sum()), 1)),
        "missed_amount": missed_amount,
        "caught_amount": caught_amount,
        "total_fraud_amount": total_fraud_amount,
        "missed_amount_share": (
            float(missed_amount / total_fraud_amount)
            if total_fraud_amount not in (None, 0)
            else None
        ),
        "missed_amount_summary": _amount_summary(amount_array, missed),
        "caught_amount_summary": _amount_summary(amount_array, caught),
        "missed_hour_histogram": missed_hour_hist,
        "all_fraud_hour_histogram": all_fraud_hour_hist,
    }


def false_positive_profile(
    y_true: Any,
    y_score: Any,
    threshold: float,
    amounts: Any | None = None,
    times: Any | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """Aggregate and row-level profile of false positives."""
    y, scores = _arrays(y_true, y_score)
    pred = (scores >= float(threshold)).astype(int)
    false_positive = (y == 0) & (pred == 1)
    amount_array = None if amounts is None else np.asarray(amounts, dtype=float).ravel()
    if amount_array is not None and len(amount_array) != len(y):
        raise ValueError("amounts must have the same length as y_true")
    hours = _hour_of_day(times)

    fp_indices = np.flatnonzero(false_positive)
    order = fp_indices[np.argsort(-scores[fp_indices], kind="mergesort")]
    top_rows = []
    for position in order[: int(top_n)]:
        row: dict[str, Any] = {
            "row_index": int(position),
            "score": float(scores[position]),
        }
        if amount_array is not None:
            row["amount"] = float(amount_array[position])
        if times is not None:
            row["time_seconds"] = float(np.asarray(times, dtype=float)[position])
            row["hour"] = int(hours[position])
        top_rows.append(row)

    hour_hist = None
    if hours is not None:
        hour_hist = {
            str(hour): int(count)
            for hour, count in zip(*np.unique(hours[false_positive], return_counts=True))
        }
    return {
        "threshold": float(threshold),
        "n_false_positives": int(false_positive.sum()),
        "false_positive_rate": float(false_positive.sum() / max(int((y == 0).sum()), 1)),
        "n_legitimate": int((y == 0).sum()),
        "false_positive_amount_summary": _amount_summary(amount_array, false_positive),
        "false_positive_hour_histogram": hour_hist,
        "top_by_score": top_rows,
    }


def feature_importance_gain(model: Any, feature_names: list[str] | None = None) -> dict[str, Any]:
    """Gain-based feature importance from an XGBoost model (optionally in a Pipeline)."""
    estimator = model
    if hasattr(estimator, "steps"):
        estimator = estimator.steps[-1][1]
    booster = estimator.get_booster()
    raw = booster.get_score(importance_type="gain")
    if not raw:
        raise ValueError("XGBoost booster has no gain-based importance scores")
    names = list(feature_names) if feature_names is not None else None
    features = []
    for key, value in raw.items():
        if (
            names is not None
            and key.startswith("f")
            and key[1:].isdigit()
            and int(key[1:]) < len(names)
        ):
            feature_name = names[int(key[1:])]
        else:
            feature_name = key
        features.append({"feature": feature_name, "gain": float(value)})
    total = float(sum(item["gain"] for item in features))
    for item in features:
        item["share"] = float(item["gain"] / total) if total > 0 else 0.0
    features.sort(key=lambda item: item["gain"], reverse=True)
    return {
        "model": "tuned_xgb",
        "importance_type": "gain",
        "total_gain": total,
        "features": features,
    }


def build_error_analysis(
    y_true: Any,
    y_score: Any,
    threshold: float,
    amounts: Any | None = None,
    times: Any | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    return {
        "missed_frauds": missed_fraud_profile(
            y_true, y_score, threshold, amounts=amounts, times=times
        ),
        "false_positives": false_positive_profile(
            y_true,
            y_score,
            threshold,
            amounts=amounts,
            times=times,
            top_n=top_n,
        ),
    }


__all__ = [
    "missed_fraud_profile",
    "false_positive_profile",
    "feature_importance_gain",
    "build_error_analysis",
]
