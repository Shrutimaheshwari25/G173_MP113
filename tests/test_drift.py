import numpy as np
import pandas as pd
from src.fuel_sales.drift import calculate_psi, compute_numeric_drift


def test_calculate_psi_identical_distributions():
    """Verify that identical distributions produce PSI close to 0 (stable)."""
    np.random.seed(42)
    expected = np.random.normal(loc=50.0, scale=10.0, size=1000)
    actual = expected.copy()

    psi_val = calculate_psi(expected, actual, num_bins=10)

    # Identical distributions should have virtually zero drift
    assert psi_val >= 0.0
    assert psi_val < 0.05, f"Expected PSI < 0.05 for identical distributions, got {psi_val}"


def test_calculate_psi_significant_drift():
    """Verify that a distinct distribution shift yields PSI >= 0.25 (critical drift)."""
    np.random.seed(42)
    expected = np.random.uniform(low=0.0, high=10.0, size=1000)
    # Severely shifted distribution
    actual = np.random.uniform(low=20.0, high=30.0, size=1000)

    psi_val = calculate_psi(expected, actual, num_bins=10)

    # A completely disjoint shift must be flagged as critical drift
    assert psi_val >= 0.25, f"Expected critical drift PSI >= 0.25, got {psi_val}"


def test_compute_numeric_drift_identifies_most_drifted():
    """Verify compute_numeric_drift correctly flags the highest drifting feature."""
    np.random.seed(42)
    n_samples = 500

    ref_df = pd.DataFrame({
        "stable_feature": np.random.normal(10, 2, n_samples),
        "mild_drift": np.random.normal(20, 5, n_samples),
        "critical_drift": np.random.uniform(0, 10, n_samples)
    })

    curr_df = pd.DataFrame({
        "stable_feature": np.random.normal(10, 2, n_samples),
        "mild_drift": np.random.normal(23, 5, n_samples),
        "critical_drift": np.random.uniform(50, 60, n_samples)  # completely shifted
    })

    numeric_cols = ["stable_feature", "mild_drift", "critical_drift"]
    psi_dict, most_drifted = compute_numeric_drift(ref_df, curr_df, numeric_cols)

    assert "stable_feature" in psi_dict
    assert "critical_drift" in psi_dict
    assert most_drifted == "critical_drift"
    assert psi_dict["critical_drift"] > psi_dict["stable_feature"]


def test_psi_zero_division_guard():
    """Verify that bins with zero counts are safely handled by epsilon without math errors."""
    expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 50)
    # Actual has values far out, resulting in empty bins
    actual = np.array([100.0, 200.0, 300.0] * 50)

    psi_val = calculate_psi(expected, actual, num_bins=5, epsilon=1e-4)
    assert not np.isnan(psi_val)
    assert not np.isinf(psi_val)
    assert psi_val > 0.0
