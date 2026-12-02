"""Tests for Causal Evaluation, Hypothesis Testing, and DoWhy Robustness."""

import numpy as np
from src.data.simulator import COVARIATE_COLS, MarketplaceSimulator
from src.evaluation.hypothesis_tests import bootstrap_qini_auuc_ci
from src.evaluation.metrics import compute_cate_calibration, compute_qini_auuc
from src.evaluation.robustness import negative_control_test, run_dowhy_refutation


def test_qini_auuc_and_bootstrap_ci():
    rng = np.random.default_rng(0)
    n = 500
    t = rng.binomial(1, 0.5, size=n)
    uplift = rng.uniform(0.1, 2.0, size=n)
    y = uplift * t + rng.normal(0, 0.5, size=n)

    metrics = compute_qini_auuc(y, uplift, t)
    assert metrics["qini"] > 0.0
    assert metrics["auuc"] > 0.0

    ci = bootstrap_qini_auuc_ci(y, uplift, t, n_bootstrap=50, seed=0)
    assert ci["qini_ci_low"] <= ci["qini"] <= ci["qini_ci_high"]


def test_calibration_and_negative_control_and_dowhy():
    sim = MarketplaceSimulator(seed=5)
    df = sim.generate_ab_data(n_units=800)

    calib = compute_cate_calibration(
        y_true=-df["delivery_duration"].to_numpy(),
        t_true=df["peak_pay"].to_numpy(),
        tau_pred=df["tau_pp_duration_savings"].to_numpy(),
        n_bins=5,
    )
    assert len(calib) == 5

    nc = negative_control_test(
        X=df[COVARIATE_COLS],
        T=df["peak_pay"].to_numpy(),
        neg_control_y=df["negative_control_engagement"].to_numpy(),
    )
    assert nc["passed"]

    dowhy_res = run_dowhy_refutation(
        df=df,
        treatment_col="peak_pay",
        outcome_col="delivery_duration",
        covariate_cols=COVARIATE_COLS,
        num_simulations=5,
    )
    assert "placebo_treatment_refuter" in dowhy_res
    assert "random_common_cause" in dowhy_res
