"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic import generate_synthetic_data  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_frame():
    """Small, reproducible synthetic dataset for fast unit tests."""
    return generate_synthetic_data(n_samples=20_000, fraud_rate=0.01, random_state=7)


@pytest.fixture(scope="session")
def small_frame():
    """Very small dataset for split/validation tests."""
    return generate_synthetic_data(n_samples=2_000, fraud_rate=0.01, random_state=11)
