import numpy as np
import pandas as pd

from fraud_mlops.components.data_drift_monitor import calculate_psi
from fraud_mlops.components.model_trainer import ModelTrainer


def test_cost_optimal_threshold_prefers_low_fn_cutoff() -> None:
    """When FN cost (INR 10,000) >> FP cost (INR 200), threshold should shift low."""
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_probs = np.array([0.02, 0.05, 0.08, 0.12, 0.15, 0.20, 0.28, 0.45, 0.75, 0.92])

    threshold, min_cost = ModelTrainer.find_cost_optimal_threshold(
        y_true=y_true,
        y_probs=y_probs,
        fn_cost=10000.0,
        fp_cost=200.0,
    )

    assert 0.20 <= threshold <= 0.28
    assert min_cost == 0.0


def test_psi_returns_near_zero_for_identical_distributions() -> None:
    """Identical reference and current series must produce PSI < 0.05."""
    rng = np.random.default_rng(42)
    ref = pd.Series(rng.normal(loc=2000.0, scale=400.0, size=2000))
    cur = pd.Series(rng.normal(loc=2000.0, scale=400.0, size=2000))

    psi = calculate_psi(ref, cur)
    assert psi < 0.05


def test_psi_detects_severe_distribution_shift() -> None:
    """A 3.5x Diwali-sale shift must breach the 0.20 severe drift threshold."""
    rng = np.random.default_rng(42)
    ref = pd.Series(rng.normal(loc=2000.0, scale=400.0, size=2000))
    cur = pd.Series(rng.normal(loc=7000.0, scale=800.0, size=2000))

    psi = calculate_psi(ref, cur)
    assert psi > 0.20
