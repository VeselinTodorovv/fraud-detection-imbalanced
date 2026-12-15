"""Project-wide configuration.

All constants that influence the experiment live here so that every stage uses
the same random seed, cost assumptions, CV settings and output locations.
Set the environment variable ``FAST_MODE=1`` for the reduced smoke-test mode.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
DOC_FIGURES_DIR = DOCS_DIR / "figures"

RANDOM_STATE = 42

# Business assumptions.
COST_REVIEW = 10.0  # cost of manually reviewing a flagged transaction
CURRENCY = "EUR"
FALLBACK_FN_COST = 500.0  # used only when the dataset has no Amount column
SENSITIVITY_COST_REVIEWS = (5, 10, 25, 50)

# Data.
TARGET_COLUMN = "Class"
OPENML_DATA_ID = 1597
# 100k rows keep the stratified fraud share within 0.01pp even with discrete
# counts around the ~0.2% fraud rate.
SYNTHETIC_N_SAMPLES = 100_000
TEST_SIZE = 0.20
TIME_SPLIT_FRACTION = 0.80
STRATIFIED_RATE_TOLERANCE_PP = 0.01

# Evaluation.
FAST_MODE = os.environ.get("FAST_MODE", "0").strip().lower() in {"1", "true", "yes", "on"}

# Full mode uses 1000 bootstrap resamples; FAST_MODE uses 100 for quick smoke runs.
BOOTSTRAP_RESAMPLES = 100 if FAST_MODE else 1000
BOOTSTRAP_CONFIDENCE = 0.95
MIN_PRECISION_FOR_RECALL = 0.90
TUNING_INNER_FOLDS = 3

# Composite labels / prefixes used for figure files.
SYNTHETIC_LABEL = "SYNTHETIC DATA"

if FAST_MODE:
    CV_FOLDS = 3
    CV_REPEATS = 1
    TUNING_N_ITER = 5
    RF_N_ESTIMATORS = 10
    XGB_N_ESTIMATORS = 100
    LGBM_N_ESTIMATORS = 100
    ISO_N_ESTIMATORS = 50
    TIME_SPLIT_CV_FOLDS = 3
    TIME_SPLIT_CV_REPEATS = 1
else:
    CV_FOLDS = 5
    CV_REPEATS = 3
    TUNING_N_ITER = 15
    RF_N_ESTIMATORS = 80
    XGB_N_ESTIMATORS = 200
    LGBM_N_ESTIMATORS = 200
    ISO_N_ESTIMATORS = 100
    TIME_SPLIT_CV_FOLDS = 3
    TIME_SPLIT_CV_REPEATS = 1


def ensure_directories() -> None:
    """Create all output directories if they do not exist."""
    for directory in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, DOCS_DIR, DOC_FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def synthetic_banner(is_synthetic: bool) -> str:
    """Text that must be attached to results when synthetic data is used."""
    return SYNTHETIC_LABEL if is_synthetic else ""


def _json_default(value: Any) -> Any:
    """Fallback encoder for numpy / path types used across the project."""
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:  # pragma: no cover - numpy is a hard dependency
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON document deterministically (UTF-8, indented)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=_json_default)
        handle.write("\n")


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
