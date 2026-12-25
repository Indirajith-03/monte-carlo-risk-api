import numpy as np
import pytest

from app.risk_metrics import compute_cvar, compute_max_drawdown, compute_var, full_risk_report
from app.simulator import run_monte_carlo


def test_simulation_shape_and_start_price():
    paths = run_monte_carlo(s0=100.0, mu=0.08, sigma=0.2, days=50, n_simulations=200, seed=42)
    assert paths.shape == (50, 200)
    assert np.all(paths[0] == 100.0)


def test_simulation_reproducibility_with_seed():
    paths_a = run_monte_carlo(s0=100.0, mu=0.08, sigma=0.2, days=30, n_simulations=100, seed=7)
    paths_b = run_monte_carlo(s0=100.0, mu=0.08, sigma=0.2, days=30, n_simulations=100, seed=7)
    assert np.array_equal(paths_a, paths_b)


def test_simulation_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        run_monte_carlo(s0=-10.0, mu=0.08, sigma=0.2)

    with pytest.raises(ValueError):
        run_monte_carlo(s0=100.0, mu=0.08, sigma=0.2, days=1)


def test_cvar_is_worse_than_or_equal_to_var():
    paths = run_monte_carlo(s0=100.0, mu=0.05, sigma=0.25, days=252, n_simulations=1000, seed=42)
    var_95 = compute_var(paths[-1], s0=100.0, confidence=0.95)
    cvar_95 = compute_cvar(paths[-1], s0=100.0, confidence=0.95)
    assert cvar_95 <= var_95


def test_max_drawdown_is_non_positive_and_report_keys():
    paths = run_monte_carlo(s0=100.0, mu=0.05, sigma=0.25, days=100, n_simulations=500, seed=42)
    mdd = compute_max_drawdown(paths)
    assert mdd <= 0.0

    report = full_risk_report(paths, s0=100.0)
    expected_keys = {
        "var_95",
        "var_99",
        "cvar_95",
        "cvar_99",
        "sharpe_ratio",
        "avg_max_drawdown",
        "expected_final_price",
        "median_final_price",
        "p05_final_price",
        "p95_final_price",
    }
    assert expected_keys.issubset(report.keys())
