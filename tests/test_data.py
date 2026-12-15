"""Data loading, synthetic fallback, and split validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from src import config
from src.data_loader import (
    load_data,
    load_raw_data,
    split_stratified,
    split_time,
    validate_split,
)
from src.synthetic import generate_synthetic_data


def test_synthetic_generator_shape_and_columns():
    df = generate_synthetic_data(n_samples=5_000, fraud_rate=0.002, random_state=1)
    assert len(df) == 5_000
    assert config.TARGET_COLUMN in df.columns
    assert "Time" in df.columns and "Amount" in df.columns
    assert df[config.TARGET_COLUMN].isin([0, 1]).all()
    assert df.isna().sum().sum() == 0
    features = [c for c in df.columns if c != config.TARGET_COLUMN]
    assert len(features) == 30
    assert set(features) == {"Time", "Amount", *(f"V{i}" for i in range(1, 29))}


def test_synthetic_generator_imbalance_time_and_amount():
    df = generate_synthetic_data(n_samples=20_000, fraud_rate=0.002, random_state=2)
    rate = df[config.TARGET_COLUMN].mean()
    # ~0.2% with a small tolerance for label noise / rounding.
    assert 0.0012 < rate < 0.0035
    assert (df["Amount"] > 0).all()
    assert df["Amount"].skew() > 0.5  # log-normal tail
    assert (df["Time"] >= 0).all() and (df["Time"] <= 172_800).all()
    assert df["Time"].skew() > 0.3
    # Classes overlap: the fraud feature means are not wildly separated.
    mean_gap = (
        df.loc[df[config.TARGET_COLUMN] == 1, ["V1", "V2", "V3"]].mean()
        - df.loc[df[config.TARGET_COLUMN] == 0, ["V1", "V2", "V3"]].mean()
    ).abs()
    assert (mean_gap < 2.0).all()


def test_synthetic_generator_is_reproducible():
    first = generate_synthetic_data(n_samples=1_000, fraud_rate=0.005, random_state=42)
    second = generate_synthetic_data(n_samples=1_000, fraud_rate=0.005, random_state=42)
    pdt.assert_frame_equal(first, second)


def test_stratified_split_tolerance_and_no_leakage():
    # Large enough that a one-row rounding difference is below 0.01pp.
    frame = generate_synthetic_data(n_samples=100_000, fraud_rate=0.01, random_state=5)
    train, test = split_stratified(frame)
    report = validate_split(train, test, rate_tolerance_pp=0.01)
    assert report["rate_tolerance_ok"]
    assert report["nan_train"] == 0 and report["nan_test"] == 0
    assert report["duplicates_between_train_test"] == 0
    # 80/20 sizes
    assert abs(len(train) / len(frame) - 0.8) < 0.01
    assert abs(report["fraud_rate_train"] - report["fraud_rate_test"]) * 100 < 0.01


def test_split_is_deterministic(synthetic_frame):
    first = split_stratified(synthetic_frame)
    second = split_stratified(synthetic_frame)
    pdt.assert_frame_equal(first[0], second[0])
    pdt.assert_frame_equal(first[1], second[1])


def test_validate_split_detects_nan_and_duplicates(small_frame):
    train, test = split_stratified(small_frame)
    train_bad = train.copy()
    train_bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_split(train_bad, test)

    # Inject an exact duplicate of a test row into train.
    leak = pd.concat([train, test.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        validate_split(leak, test)


def test_validate_split_rate_tolerance_can_fail():
    train = pd.DataFrame(
        {"row": np.arange(100), config.TARGET_COLUMN: [1] * 10 + [0] * 90}
    )
    test = pd.DataFrame(
        {"row": np.arange(100, 200), config.TARGET_COLUMN: [1] * 30 + [0] * 70}
    )
    with pytest.raises(ValueError, match="Fraud-rate"):
        validate_split(train, test, rate_tolerance_pp=0.01)


def test_time_split_uses_earliest_eighty_percent():
    frame = pd.DataFrame(
        {
            "Time": [10, 1, 5, 3, 2, 4, 9, 8, 7, 6],
            "feat": np.arange(10),
            config.TARGET_COLUMN: [0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        }
    )
    train, test = split_time(frame, train_fraction=0.8)
    assert len(train) == 8 and len(test) == 2
    assert train["Time"].max() <= test["Time"].min()
    assert list(train["Time"]) == sorted(frame["Time"])[:8]
    with pytest.raises(ValueError, match="Time"):
        split_time(frame.drop(columns=["Time"]))


def test_source_priority_local_then_openml_then_synthetic(tmp_path, monkeypatch, small_frame):
    """Priority: local file wins, then OpenML, then synthetic fallback."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # 1) No local file, no OpenML, no Kaggle credentials -> synthetic fallback.
    monkeypatch.setattr("src.data_loader._read_openml", lambda d: None)
    monkeypatch.setattr("src.data_loader._read_kaggle", lambda d: None)
    df, info = load_raw_data(data_dir)
    assert info["source"] == "synthetic"
    assert info["is_synthetic"] is True
    assert info["source_priority"] == 4
    assert "synthetic" in [a["source"] for a in info["attempts"] if a["status"] == "used"]

    # 2) A local file takes precedence over OpenML and synthetic.
    small_frame.to_csv(data_dir / "creditcard.csv", index=False)
    df, info = load_raw_data(data_dir)
    assert info["source"] == "local:data/creditcard.csv"
    assert info["source_priority"] == 1
    assert info["is_synthetic"] is False

    # 3) Without a local file, a successful OpenML read is used.
    (data_dir / "creditcard.csv").unlink()
    monkeypatch.setattr(
        "src.data_loader._read_openml",
        lambda d: (
            small_frame.copy(),
            {"source": "openml:data_id=1597", "source_priority": 2, "is_synthetic": False},
        ),
    )
    df, info = load_raw_data(data_dir)
    assert info["source"].startswith("openml")
    assert info["is_synthetic"] is False


def test_load_data_writes_source_and_split_report(tmp_path):
    # Write a local split-able dataset to keep the test hermetic and fast.
    frame = generate_synthetic_data(n_samples=100_000, fraud_rate=0.01, random_state=3)
    tmp_data = tmp_path / "data"
    tmp_data.mkdir()
    frame.to_csv(tmp_data / "creditcard.csv", index=False)

    import src.data_loader as dl

    old_results = dl.config.RESULTS_DIR
    dl.config.RESULTS_DIR = tmp_path / "results"
    try:
        bundle = dl.load_data(data_dir=tmp_data, save=True)
    finally:
        dl.config.RESULTS_DIR = old_results

    assert not bundle.is_synthetic
    assert bundle.time_train is not None and bundle.time_test is not None
    assert len(bundle.train) + len(bundle.test) == len(frame)
    written = json.loads((tmp_path / "results" / "class_distribution.json").read_text(encoding="utf-8"))
    assert written["source"] == "local:data/creditcard.csv"
    assert written["is_synthetic"] is False
    assert written["splits"]["stratified"]["rate_tolerance_ok"] is True
    assert written["splits"]["time"] is not None
    assert "fraud_rate_train_pct" in written["splits"]["stratified"]
    # Time split respects chronology.
    assert bundle.time_train["Time"].max() <= bundle.time_test["Time"].min()


def test_load_data_records_synthetic_label(tmp_path, monkeypatch):
    import src.data_loader as dl

    monkeypatch.setattr(dl, "_read_local", lambda d: None)
    monkeypatch.setattr(dl, "_read_openml", lambda d: None)
    monkeypatch.setattr(dl, "_read_kaggle", lambda d: None)
    old_results = dl.config.RESULTS_DIR
    dl.config.RESULTS_DIR = tmp_path / "results"
    try:
        bundle = dl.load_data(
            data_dir=tmp_path / "data", save=True, rate_tolerance_pp=None
        )
    finally:
        dl.config.RESULTS_DIR = old_results
    assert bundle.is_synthetic is True
    assert bundle.info["synthetic_label"] == "SYNTHETIC DATA"
    assert bundle.time_train is None
    written = json.loads((tmp_path / "results" / "class_distribution.json").read_text(encoding="utf-8"))
    assert written["is_synthetic"] is True
    assert written["synthetic_label"] == "SYNTHETIC DATA"
    assert written["splits"]["time"] is None
