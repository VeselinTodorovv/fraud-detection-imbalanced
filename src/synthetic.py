"""Synthetic fallback dataset.

This generator is used only when no real source (local CSV, OpenML, Kaggle)
is available.  It mimics the structure of the ULB credit-card data: 28
anonymised-like continuous features, ``Time`` and ``Amount`` columns, a
strong class imbalance (~0.2%), strongly overlapping classes and a small
amount of label noise.

Everything produced from this generator is labelled ``SYNTHETIC DATA``; the
conclusions do not transfer to the real world.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def generate_synthetic_data(
    n_samples: int = config.SYNTHETIC_N_SAMPLES,
    fraud_rate: float = 0.002,
    random_state: int = config.RANDOM_STATE,
    label_noise: float = 0.02,
) -> pd.DataFrame:
    """Return a synthetic fraud dataset with ``Time``, ``Amount`` and ``Class``.

    Parameters
    ----------
    n_samples:
        Number of rows to generate.
    fraud_rate:
        Fraction of rows that are fraud *before* label noise.
    random_state:
        Seed for reproducibility.
    label_noise:
        Fraction of each class whose label is flipped: ``label_noise`` of
        frauds become legitimate and ``label_noise / 100`` of legitimate rows
        become fraud.  This keeps the overall imbalance close to ~0.2% while
        ensuring that the classes are not perfectly separable.
    """
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be in (0, 1)")

    rng = np.random.default_rng(random_state)
    n_features = 28
    n_fraud = max(1, int(round(n_samples * fraud_rate)))

    latent = np.zeros(n_samples, dtype=np.int8)
    latent[rng.choice(n_samples, size=n_fraud, replace=False)] = 1

    # Majority class: standard normal.  Fraud class: small shifts on a subset
    # of dimensions so that the classes heavily overlap.
    X = rng.standard_normal((n_samples, n_features)).astype(np.float64)
    shift = np.zeros(n_features)
    shifted = rng.choice(n_features, size=8, replace=False)
    shift[shifted] = rng.uniform(0.35, 0.9, size=8) * rng.choice([-1.0, 1.0], size=8)
    X[latent == 1] += shift
    # Correlated noise makes the problem a little more realistic and reduces
    # the benefit of very flexible trees.
    mixing = rng.normal(0.0, 0.15, size=(n_features, n_features))
    X = X @ (np.eye(n_features) + mixing) * 0.9

    # Amount is log-normal, with fraud amounts drawn from a slightly wider
    # distribution.  Time is a log-normal duration over roughly two days.
    amounts = rng.lognormal(mean=np.log(80.0), sigma=1.25, size=n_samples)
    fraud_amounts = rng.lognormal(mean=np.log(120.0), sigma=1.35, size=n_samples)
    amounts = np.where(latent == 1, fraud_amounts, amounts)
    amounts = np.clip(amounts, 0.01, 25_000.0)

    time_values = rng.lognormal(mean=np.log(43_200.0), sigma=0.85, size=n_samples)
    time_values = np.clip(time_values, 0.0, 172_800.0)
    time_values.sort()

    # Label noise.  This is what makes the "labels" differ from the latent
    # generator state, so a perfect classifier is not possible.
    y = latent.copy()
    positive_idx = np.flatnonzero(latent == 1)
    negative_idx = np.flatnonzero(latent == 0)
    n_pos_flip = rng.binomial(len(positive_idx), label_noise)
    n_neg_flip = rng.binomial(len(negative_idx), label_noise / 100.0)
    if n_pos_flip:
        y[rng.choice(positive_idx, size=n_pos_flip, replace=False)] = 0
    if n_neg_flip:
        y[rng.choice(negative_idx, size=n_neg_flip, replace=False)] = 1

    data = {f"V{i}": X[:, i - 1] for i in range(1, n_features + 1)}
    data["Time"] = time_values
    data["Amount"] = amounts
    data[config.TARGET_COLUMN] = y.astype(int)
    columns = list(data.keys())
    # Put the target last, matching the ULB CSV layout.
    feature_columns = [c for c in columns if c != config.TARGET_COLUMN]
    df = pd.DataFrame(data)[feature_columns + [config.TARGET_COLUMN]]
    return df
