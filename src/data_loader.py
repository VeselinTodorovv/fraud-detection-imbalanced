"""Data loading, cleaning and train/test splitting.

Source priority (first available wins):
1. ``data/creditcard.csv`` (local file)
2. OpenML dataset 1597 (``sklearn.datasets.fetch_openml``), parsed result cached
   under ``data/openml_creditcard.pkl``
3. Kaggle API download, if credentials are available
4. Synthetic fallback (:mod:`src.synthetic`), clearly labelled

Every stage records which source was used; the information is written to
``results/class_distribution.json`` by :func:`load_data`.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import pickle
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.synthetic import generate_synthetic_data

logger = logging.getLogger(__name__)

TARGET = config.TARGET_COLUMN
_DROP_COLUMNS = {"Unnamed: 0", "index", "id"}


@dataclass
class DataBundle:
    """Container returned by :func:`load_data`."""

    train: pd.DataFrame
    test: pd.DataFrame
    info: dict[str, Any]
    time_train: pd.DataFrame | None = None
    time_test: pd.DataFrame | None = None

    @property
    def feature_columns(self) -> list[str]:
        return [c for c in self.train.columns if c != TARGET]

    @property
    def is_synthetic(self) -> bool:
        return bool(self.info.get("is_synthetic", False))


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _read_local(data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    path = data_dir / "creditcard.csv"
    if not path.exists():
        return None
    logger.info("Loading local data from %s", path)
    return pd.read_csv(path), {
        "source": "local:data/creditcard.csv",
        "source_priority": 1,
        "is_synthetic": False,
    }


def _read_openml(data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    cache = data_dir / "openml_creditcard.pkl"
    if cache.exists():
        logger.info("Loading cached OpenML data from %s", cache)
        return pd.read_pickle(cache), {
            "source": f"openml:data_id={config.OPENML_DATA_ID}",
            "source_priority": 2,
            "is_synthetic": False,
            "cache": "parsed_cache",
        }

    from sklearn.datasets import fetch_openml

    logger.info("Fetching OpenML dataset %s ...", config.OPENML_DATA_ID)
    started = time.perf_counter()
    bunch = fetch_openml(
        data_id=config.OPENML_DATA_ID,
        as_frame=True,
        data_home=str(data_dir / "openml"),
        parser="auto",
    )
    frame = bunch.frame.copy()
    if TARGET not in frame.columns:
        # Some sklearn/OpenML combinations expose the target separately.
        target = bunch.target
        if target is None:
            raise ValueError("OpenML dataset has no target column")
        frame[TARGET] = target
    try:
        frame.to_pickle(cache)
    except Exception as exc:  # pragma: no cover - cache failure should not be fatal
        logger.warning("Could not write parsed OpenML cache %s: %s", cache, exc)
    logger.info(
        "OpenML fetch finished in %.1fs, shape=%s", time.perf_counter() - started, frame.shape
    )
    return frame, {
        "source": f"openml:data_id={config.OPENML_DATA_ID}",
        "source_priority": 2,
        "is_synthetic": False,
        "cache": "downloaded",
        "fetch_seconds": round(time.perf_counter() - started, 2),
    }


def _kaggle_credentials() -> tuple[str, str] | None:
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")
    if user and key:
        return user, key
    path = Path.home() / ".kaggle" / "kaggle.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("username") and payload.get("key"):
                return payload["username"], payload["key"]
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not read Kaggle credentials: %s", exc)
    return None


def _read_kaggle(data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    credentials = _kaggle_credentials()
    if credentials is None:
        logger.info("Kaggle source skipped: no credentials")
        return None
    dest = data_dir / "kaggle_creditcard.csv"
    if dest.exists():
        return pd.read_csv(dest), {
            "source": "kaggle:mlg-ulb/creditcardfraud",
            "source_priority": 3,
            "is_synthetic": False,
        }
    logger.info("Downloading Kaggle dataset mlg-ulb/creditcardfraud ...")
    token = base64.b64encode(f"{credentials[0]}:{credentials[1]}".encode()).decode()
    request = urllib.request.Request(
        "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud",
        headers={"Authorization": f"Basic {token}"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
        if csv_name is None:
            raise ValueError("Kaggle archive contains no CSV")
        with zf.open(csv_name) as csv_handle:
            frame = pd.read_csv(csv_handle)
    frame.to_csv(dest, index=False)
    return frame, {
        "source": "kaggle:mlg-ulb/creditcardfraud",
        "source_priority": 3,
        "is_synthetic": False,
    }


def _read_synthetic() -> tuple[pd.DataFrame, dict[str, Any]]:
    logger.warning(
        "No real data source available - using SYNTHETIC DATA. "
        "Results do not transfer to the real world."
    )
    frame = generate_synthetic_data(n_samples=config.SYNTHETIC_N_SAMPLES)
    return frame, {
        "source": "synthetic",
        "source_priority": 4,
        "is_synthetic": True,
    }


def _prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalise columns, drop unusable rows and return cleaning statistics."""
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    for column in list(frame.columns):
        if column in _DROP_COLUMNS:
            frame = frame.drop(columns=[column])
    if TARGET not in frame.columns:
        # Be forgiving about casing (e.g. "class" in some mirrors).
        matches = [c for c in frame.columns if c.lower() == TARGET.lower()]
        if not matches:
            raise ValueError(f"Target column {TARGET!r} not found in data")
        frame = frame.rename(columns={matches[0]: TARGET})

    feature_columns = [c for c in frame.columns if c != TARGET]
    if not feature_columns:
        raise ValueError("Dataset has no feature columns")

    # All features must be numeric; this dataset family is fully numeric.
    for column in feature_columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            converted = pd.to_numeric(frame[column], errors="coerce")
            if converted.notna().sum() == frame[column].notna().sum():
                frame[column] = converted
            else:
                raise ValueError(f"Non-numeric feature column {column!r} is not supported")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise").astype(int)
    if not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target column must be binary 0/1")

    n_raw = int(len(frame))
    n_duplicates = int(frame.duplicated().sum())
    if n_duplicates:
        frame = frame.drop_duplicates()
    n_nan_rows = int(frame.isna().any(axis=1).sum())
    if n_nan_rows:
        frame = frame.dropna()
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError("Dataset is empty after cleaning")
    stats = {
        "n_rows_raw": n_raw,
        "duplicates_removed": n_duplicates,
        "rows_dropped_nan": n_nan_rows,
        "n_rows_clean": int(len(frame)),
        "n_features": len(feature_columns),
        "feature_columns": feature_columns,
        "target": TARGET,
    }
    return frame, stats


def load_raw_data(
    data_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw data following the documented source priority."""
    data_dir = Path(data_dir) if data_dir is not None else config.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    attempts: list[dict[str, str]] = []
    sources = [
        ("local", lambda: _read_local(data_dir)),
        ("openml", lambda: _read_openml(data_dir)),
        ("kaggle", lambda: _read_kaggle(data_dir)),
        ("synthetic", lambda: _read_synthetic()),
    ]
    for name, loader in sources:
        try:
            result = loader()
        except Exception as exc:
            logger.warning("Data source %s failed: %s", name, exc)
            attempts.append({"source": name, "status": f"failed: {type(exc).__name__}: {exc}"})
            continue
        if result is None:
            attempts.append({"source": name, "status": "not_available"})
            continue
        frame, info = result
        attempts.append({"source": name, "status": "used"})
        frame, cleaning = _prepare(frame)
        info = {**info, **cleaning, "attempts": attempts}
        logger.info(
            "Using data source %s (priority %s); rows=%s features=%s",
            info["source"],
            info["source_priority"],
            len(frame),
            info["n_features"],
        )
        return frame, info

    raise RuntimeError("No data source available")  # pragma: no cover


# ---------------------------------------------------------------------------
# Splitting and validation
# ---------------------------------------------------------------------------
def split_stratified(
    frame: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split preserving the class distribution."""
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame[TARGET],
        shuffle=True,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_time(
    frame: pd.DataFrame,
    train_fraction: float = config.TIME_SPLIT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temporal split: earliest ``train_fraction`` rows train, the rest test."""
    if "Time" not in frame.columns:
        raise ValueError("Time column is required for the temporal split")
    ordered = frame.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n_train = int(len(ordered) * train_fraction)
    train = ordered.iloc[:n_train].reset_index(drop=True)
    test = ordered.iloc[n_train:].reset_index(drop=True)
    return train, test


def _row_hashes(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(frame, index=False)


def validate_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    rate_tolerance_pp: float | None = None,
) -> dict[str, Any]:
    """Return diagnostics for a split and raise on NaN or cross-split duplicates."""
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Both train and test splits must be non-empty")
    nan_train = int(train.isna().sum().sum())
    nan_test = int(test.isna().sum().sum())
    if nan_train or nan_test:
        raise ValueError(f"NaN values found (train={nan_train}, test={nan_test})")
    overlap = set(_row_hashes(train)) & set(_row_hashes(test))
    if overlap:
        raise ValueError(f"{len(overlap)} duplicated rows found between train and test")

    rate_train = float(train[TARGET].mean())
    rate_test = float(test[TARGET].mean())
    diff_pp = abs(rate_train - rate_test) * 100.0
    report = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "fraud_train": int(train[TARGET].sum()),
        "fraud_test": int(test[TARGET].sum()),
        "fraud_rate_train": rate_train,
        "fraud_rate_test": rate_test,
        "fraud_rate_train_pct": rate_train * 100.0,
        "fraud_rate_test_pct": rate_test * 100.0,
        "abs_diff_pp": diff_pp,
        "nan_train": nan_train,
        "nan_test": nan_test,
        "duplicates_between_train_test": 0,
    }
    if rate_tolerance_pp is not None:
        report["rate_tolerance_pp"] = float(rate_tolerance_pp)
        report["rate_tolerance_ok"] = bool(diff_pp <= rate_tolerance_pp)
        if not report["rate_tolerance_ok"]:
            raise ValueError(
                f"Fraud-rate difference {diff_pp:.4f}pp exceeds tolerance {rate_tolerance_pp}pp"
            )
    return report


def load_data(
    data_dir: Path | str | None = None,
    save: bool = True,
    rate_tolerance_pp: float | None = config.STRATIFIED_RATE_TOLERANCE_PP,
) -> DataBundle:
    """Load, clean, split and describe the data in one call."""
    frame, info = load_raw_data(data_dir)
    feature_columns = info["feature_columns"]
    train, test = split_stratified(frame)
    strat_report = validate_split(train, test, rate_tolerance_pp=rate_tolerance_pp)

    time_train = time_test = None
    time_report = None
    if not info["is_synthetic"]:
        if "Time" in frame.columns:
            time_train, time_test = split_time(frame)
            time_report = validate_split(time_train, time_test)
        else:
            # The OpenML copy of this dataset has no Time column; the temporal
            # robustness check can then only be skipped (recorded explicitly).
            time_report = {
                "skipped": True,
                "reason": "Time column is not present in the loaded dataset",
            }

    info = {
        **info,
        "is_synthetic": bool(info["is_synthetic"]),
        "synthetic_label": config.synthetic_banner(bool(info["is_synthetic"])),
        "time_range": (
            {
                "min_seconds": float(frame["Time"].min()),
                "max_seconds": float(frame["Time"].max()),
                "duration_hours": float((frame["Time"].max() - frame["Time"].min()) / 3600.0),
            }
            if "Time" in frame.columns
            else None
        ),
        "splits": {
            "stratified": strat_report,
            "stratified_config": {
                "test_size": config.TEST_SIZE,
                "random_state": config.RANDOM_STATE,
                "stratified": True,
            },
            "time": time_report,
            "time_config": (
                {"train_fraction": config.TIME_SPLIT_FRACTION}
                if time_report and not time_report.get("skipped")
                else None
            ),
        },
        "feature_columns": feature_columns,
        "n_features": len(feature_columns),
        "n_rows_clean": int(len(frame)),
    }
    bundle = DataBundle(
        train=train,
        test=test,
        info=info,
        time_train=time_train,
        time_test=time_test,
    )

    if info["is_synthetic"]:
        logger.warning("SYNTHETIC DATA in use: all results must carry the label.")

    if save:
        config.write_json(config.RESULTS_DIR / "class_distribution.json", info)
        logger.info("Saved %s", config.RESULTS_DIR / "class_distribution.json")
    return bundle


__all__ = [
    "DataBundle",
    "load_raw_data",
    "load_data",
    "split_stratified",
    "split_time",
    "validate_split",
]
