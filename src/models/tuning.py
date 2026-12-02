"""Optuna (TPE sampler) hyperparameter tuning for R-Learner LightGBM models."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold

from src.models.r_learner import RLearnerLGBM

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_r_learner_params(
    X: pd.DataFrame,
    T: np.ndarray,
    Y: np.ndarray,
    X_nuisance: Optional[pd.DataFrame] = None,
    n_trials: int = 100,
    timeout_seconds: Optional[int] = 180,
    n_folds: int = 3,
    softplus_beta: float = 1.0,
    enforce_non_negative: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Tune LightGBM hyperparameters using Optuna TPE minimizing out-of-fold R-loss.

    Search space aligns with blueprint specifications:
    - num_leaves: 16..64
    - learning_rate: 0.02..0.10
    - feature_fraction: 0.6..0.9
    - min_data_in_leaf: 50..200
    """
    X_arr = X.to_numpy(dtype=float)
    X_nuis = X_nuisance.to_numpy(dtype=float) if X_nuisance is not None else X_arr
    T_arr = np.asarray(T, dtype=float).ravel()
    Y_arr = np.asarray(Y, dtype=float).ravel()

    # Precompute cross-fitted residuals once with a solid baseline nuisance model,
    # or tune jointly via R-loss on validation folds. Precomputing OOF residuals
    # makes tuning the effect model fast and directly optimizes the causal R-loss.
    base_learner = RLearnerLGBM(
        n_folds=n_folds,
        softplus_beta=softplus_beta,
        enforce_non_negative=enforce_non_negative,
        random_state=random_state,
    )
    base_learner.fit(X, T_arr, Y_arr, X_nuisance=X_nuis)
    y_res = base_learner.y_res_
    t_res = base_learner.t_res_

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    splits = list(kf.split(X_arr))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 16, 64),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 0.9),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 200),
            "n_estimators": trial.suggest_int("n_estimators", 80, 250),
        }

        fold_losses = []
        for tr_idx, va_idx in splits:
            learner = RLearnerLGBM(
                n_folds=3,
                softplus_beta=softplus_beta,
                enforce_non_negative=enforce_non_negative,
                outcome_params=params,
                propensity_params=params,
                effect_params=params,
                random_state=random_state,
            )
            learner.fit(X_arr[tr_idx], T_arr[tr_idx], Y_arr[tr_idx], X_nuisance=X_nuis[tr_idx])
            tau_val = learner.predict(X_arr[va_idx])
            r_loss = float(np.mean((y_res[va_idx] - tau_val * t_res[va_idx]) ** 2))
            fold_losses.append(r_loss)

        return float(np.mean(fold_losses))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout_seconds)
    return dict(study.best_params)
