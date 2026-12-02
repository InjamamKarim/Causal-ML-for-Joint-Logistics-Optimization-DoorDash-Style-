"""Statistical hypothesis testing for CATE models and simulated policy value."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_qini_auuc
from src.models.r_learner import RLearnerLGBM


def bootstrap_qini_auuc_ci(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment_binary: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute bootstrap 95% confidence intervals for Qini and AUUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y = np.asarray(y_true, dtype=float)
    u = np.asarray(uplift_pred, dtype=float)
    t = np.asarray(treatment_binary, dtype=int)

    point = compute_qini_auuc(y, u, t)
    qini_samples = np.empty(n_bootstrap, dtype=float)
    auuc_samples = np.empty(n_bootstrap, dtype=float)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        # Ensure both treatment arms appear in bootstrap sample
        if len(np.unique(t[idx])) < 2:
            qini_samples[b] = point["qini"]
            auuc_samples[b] = point["auuc"]
            continue
        res = compute_qini_auuc(y[idx], u[idx], t[idx])
        qini_samples[b] = res["qini"]
        auuc_samples[b] = res["auuc"]

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "qini": point["qini"],
        "qini_ci_low": float(np.percentile(qini_samples, lo_q)),
        "qini_ci_high": float(np.percentile(qini_samples, hi_q)),
        "auuc": point["auuc"],
        "auuc_ci_low": float(np.percentile(auuc_samples, lo_q)),
        "auuc_ci_high": float(np.percentile(auuc_samples, hi_q)),
    }


def permutation_placebo_test(
    X_train: pd.DataFrame,
    T_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: pd.DataFrame,
    T_val_binary: np.ndarray,
    Y_val: np.ndarray,
    X_nuis_train: Optional[pd.DataFrame] = None,
    n_permutations: int = 100,
    lgb_params: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Permutation-based placebo test under H0: no heterogeneous treatment effect.

    Permutes treatment assignment T_train, re-estimates R-learner CATE, and
    compares the observed Qini score on holdout RCT data against the null distribution.
    """
    rng = np.random.default_rng(seed)
    fast_params = {
        "num_leaves": 16,
        "learning_rate": 0.08,
        "n_estimators": 80,
        "min_data_in_leaf": 50,
        **(lgb_params or {}),
    }

    obs_model = RLearnerLGBM(
        n_folds=3,
        outcome_params=fast_params,
        propensity_params=fast_params,
        effect_params=fast_params,
        random_state=seed,
    )
    obs_model.fit(X_train, T_train, Y_train, X_nuisance=X_nuis_train)
    obs_tau = obs_model.predict(X_val)
    obs_qini = compute_qini_auuc(Y_val, obs_tau, T_val_binary)["qini"]
    obs_spread = float(np.std(obs_tau))

    null_qinis = np.empty(n_permutations, dtype=float)
    null_spreads = np.empty(n_permutations, dtype=float)

    for i in range(n_permutations):
        t_perm = rng.permutation(T_train)
        m_perm = RLearnerLGBM(
            n_folds=3,
            outcome_params=fast_params,
            propensity_params=fast_params,
            effect_params=fast_params,
            random_state=seed + i + 1,
        )
        m_perm.fit(X_train, t_perm, Y_train, X_nuisance=X_nuis_train)
        tau_perm = m_perm.predict(X_val)
        null_qinis[i] = compute_qini_auuc(Y_val, tau_perm, T_val_binary)["qini"]
        null_spreads[i] = float(np.std(tau_perm))

    p_value_qini = float((np.sum(null_qinis >= obs_qini) + 1) / (n_permutations + 1))
    return {
        "observed_qini": obs_qini,
        "null_qini_mean": float(np.mean(null_qinis)),
        "observed_tau_std": obs_spread,
        "null_tau_std_mean": float(np.mean(null_spreads)),
        "p_value": p_value_qini,
        "passed": bool(p_value_qini < 0.05),
    }


def paired_bootstrap_policy_test(
    cost_causal: np.ndarray,
    cost_baseline: np.ndarray,
    dur_causal: np.ndarray,
    dur_baseline: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test comparing simulated Policy Value (cost & duration)."""
    rng = np.random.default_rng(seed)
    n = len(cost_causal)
    dc = np.asarray(cost_causal) - np.asarray(cost_baseline)
    dd = np.asarray(dur_causal) - np.asarray(dur_baseline)

    cost_diffs = np.empty(n_bootstrap, dtype=float)
    dur_diffs = np.empty(n_bootstrap, dtype=float)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        cost_diffs[b] = float(np.mean(dc[idx]))
        dur_diffs[b] = float(np.mean(dd[idx]))

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    # Two-sided bootstrap p-value for cost difference
    p_val_cost = float(2.0 * min(np.mean(cost_diffs >= 0), np.mean(cost_diffs <= 0)))
    return {
        "mean_cost_diff": float(np.mean(dc)),
        "cost_diff_ci_low": float(np.percentile(cost_diffs, lo_q)),
        "cost_diff_ci_high": float(np.percentile(cost_diffs, hi_q)),
        "p_value_cost": min(p_val_cost, 1.0),
        "mean_duration_diff": float(np.mean(dd)),
        "duration_diff_ci_low": float(np.percentile(dur_diffs, lo_q)),
        "duration_diff_ci_high": float(np.percentile(dur_diffs, hi_q)),
    }
