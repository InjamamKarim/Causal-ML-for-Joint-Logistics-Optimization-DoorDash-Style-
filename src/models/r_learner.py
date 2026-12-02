"""R-Learner with LightGBM base learners and Softplus non-negativity constraint.

Implements Robinson residualization (R-Learner) with K-fold cross-fitting for
nuisance models m(x) = E[Y|X] and e(x) = E[T|X], followed by a custom-objective
LightGBM effect model tau(x) = softplus(f(x)) >= 0.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.data.simulator import COVARIATE_COLS


def softplus(x: np.ndarray | float, beta: float = 1.0) -> np.ndarray | float:
    """Smooth approximation of ReLU; enforces non-negative HTE tau(x) >= 0."""
    z = np.asarray(x, dtype=float) * beta
    # Numerically stable softplus: log(1 + exp(z)) = max(z, 0) + log1p(exp(-|z|))
    res = (np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))) / beta
    return float(res) if np.ndim(x) == 0 else res


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def make_softplus_r_loss(
    t_res: np.ndarray,
    y_res: np.ndarray,
    beta: float = 1.0,
    enforce_non_negative: bool = True,
) -> Callable[[np.ndarray, lgb.Dataset], Tuple[np.ndarray, np.ndarray]]:
    """Create LightGBM custom objective for R-learner with optional softplus link."""

    def objective(preds: np.ndarray, train_data: lgb.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        if enforce_non_negative:
            tau = softplus(preds, beta=beta)
            p = _sigmoid(beta * preds)
        else:
            tau = preds
            p = np.ones_like(preds)

        residual = tau * t_res - y_res
        grad = residual * t_res * p
        # Gauss-Newton Hessian guarantees positive definiteness and stable leaf updates
        hess = np.maximum((t_res * p) ** 2, 1e-6)
        return grad, hess

    return objective


class RLearnerLGBM:
    """R-Learner CATE estimator using LightGBM for nuisance and effect models."""

    def __init__(
        self,
        n_folds: int = 5,
        softplus_beta: float = 1.0,
        enforce_non_negative: bool = True,
        outcome_params: Optional[Dict[str, Any]] = None,
        propensity_params: Optional[Dict[str, Any]] = None,
        effect_params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.n_folds = n_folds
        self.softplus_beta = softplus_beta
        self.enforce_non_negative = enforce_non_negative
        self.random_state = random_state

        default_lgb = {
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "min_data_in_leaf": 80,
            "n_estimators": 200,
            "verbose": -1,
            "random_state": random_state,
        }
        self.outcome_params = {**default_lgb, **(outcome_params or {})}
        self.propensity_params = {**default_lgb, **(propensity_params or {})}
        self.effect_params = {**default_lgb, **(effect_params or {})}

        self.outcome_models_: List[lgb.LGBMRegressor] = []
        self.propensity_models_: List[lgb.LGBMRegressor] = []
        self.effect_booster_: Optional[lgb.Booster] = None
        self.y_res_: Optional[np.ndarray] = None
        self.t_res_: Optional[np.ndarray] = None
        self.m_hat_: Optional[np.ndarray] = None
        self.e_hat_: Optional[np.ndarray] = None
        self.feature_names_: List[str] = []

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        X_nuisance: Optional[pd.DataFrame | np.ndarray] = None,
    ) -> "RLearnerLGBM":
        """Fit cross-fitted nuisance models and the softplus-constrained effect model."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            self.feature_names_ = [f"f_{i}" for i in range(X_arr.shape[1])]

        X_nuis = (
            X_nuisance.to_numpy(dtype=float)
            if isinstance(X_nuisance, pd.DataFrame)
            else (np.asarray(X_nuisance, dtype=float) if X_nuisance is not None else X_arr)
        )
        T_arr = np.asarray(T, dtype=float).ravel()
        Y_arr = np.asarray(Y, dtype=float).ravel()

        n = len(Y_arr)
        m_hat = np.zeros(n, dtype=float)
        e_hat = np.zeros(n, dtype=float)
        self.outcome_models_ = []
        self.propensity_models_ = []

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in kf.split(X_nuis):
            m_model = lgb.LGBMRegressor(**self.outcome_params)
            m_model.fit(X_nuis[train_idx], Y_arr[train_idx])
            m_hat[val_idx] = m_model.predict(X_nuis[val_idx])
            self.outcome_models_.append(m_model)

            e_model = lgb.LGBMRegressor(**self.propensity_params)
            e_model.fit(X_nuis[train_idx], T_arr[train_idx])
            e_hat[val_idx] = e_model.predict(X_nuis[val_idx])
            self.propensity_models_.append(e_model)

        self.m_hat_ = m_hat
        self.e_hat_ = e_hat
        self.y_res_ = Y_arr - m_hat
        self.t_res_ = T_arr - e_hat

        # Stage 2: Fit effect model tau(x) minimizing E[(Y_res - tau(x) * T_res)^2]
        eff_params = dict(self.effect_params)
        n_estimators = int(eff_params.pop("n_estimators", 200))
        eff_params.pop("objective", None)
        eff_params.setdefault("verbose", -1)
        eff_params.setdefault("seed", self.random_state)

        # Initialize raw score at 0.0 so softplus(0) = log(2)/beta
        init_score = np.zeros(n, dtype=float)
        dtrain = lgb.Dataset(
            X_arr,
            label=self.y_res_,
            init_score=init_score,
            feature_name=self.feature_names_,
            free_raw_data=False,
        )
        obj_fn = make_softplus_r_loss(
            t_res=self.t_res_,
            y_res=self.y_res_,
            beta=self.softplus_beta,
            enforce_non_negative=self.enforce_non_negative,
        )
        eff_params["objective"] = obj_fn
        self.effect_booster_ = lgb.train(
            eff_params,
            dtrain,
            num_boost_round=n_estimators,
        )
        return self

    def predict_raw(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict raw unconstrained scores f(x) before softplus."""
        if self.effect_booster_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return self.effect_booster_.predict(X_arr, raw_score=True)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE tau(x) = softplus(f(x)) >= 0."""
        raw = self.predict_raw(X)
        if self.enforce_non_negative:
            return softplus(raw, beta=self.softplus_beta)
        return raw

    def nuisance_feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Aggregate gain/split feature importance across cross-fitted nuisance models."""
        if not self.outcome_models_:
            raise RuntimeError("Model must be fitted first.")
        n_nuis_feats = self.outcome_models_[0].n_features_in_
        feat_names = (
            self.feature_names_
            if len(self.feature_names_) == n_nuis_feats
            else [f"f_{i}" for i in range(n_nuis_feats)]
        )
        out_imp = np.mean(
            [m.booster_.feature_importance(importance_type=importance_type) for m in self.outcome_models_],
            axis=0,
        )
        prop_imp = np.mean(
            [m.booster_.feature_importance(importance_type=importance_type) for m in self.propensity_models_],
            axis=0,
        )
        return pd.DataFrame(
            {
                "feature": feat_names,
                "outcome_importance": out_imp,
                "propensity_importance": prop_imp,
            }
        ).sort_values("outcome_importance", ascending=False, ignore_index=True)


class JointCausalModel:
    """Bundles the 4 lever-outcome R-learners and baseline outcome models.

    Sign conventions (all 4 CATE models have non-negative expected effects >= 0):
    1. pp_duration_savings: reduction in delivery duration per unit of transformed peak_pay
    2. pp_cost_increase: increase in total cost per $1 of peak_pay
    3. br_duration_degradation: increase in delivery duration per 10pp of batch_rate
    4. br_cost_savings: reduction in total cost per 10pp of batch_rate
    """

    def __init__(
        self,
        n_folds: int = 5,
        softplus_beta: float = 1.0,
        enforce_non_negative: bool = True,
        lgb_params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.n_folds = n_folds
        self.softplus_beta = softplus_beta
        self.enforce_non_negative = enforce_non_negative
        self.lgb_params = lgb_params or {}
        self.random_state = random_state

        self.models: Dict[str, RLearnerLGBM] = {}
        self.base_duration_model: Optional[lgb.LGBMRegressor] = None
        self.base_cost_model: Optional[lgb.LGBMRegressor] = None

    @staticmethod
    def transform_peak_pay(peak_pay: np.ndarray) -> np.ndarray:
        """Diminishing-returns basis for peak pay incentives."""
        return 1.35 * (np.sqrt(np.maximum(peak_pay, 0.0) + 0.25) - 0.5)

    @staticmethod
    def transform_batch_rate(batch_rate: np.ndarray) -> np.ndarray:
        """Express batch rate in 10-percentage-point increments."""
        return batch_rate / 0.10

    def fit(self, df: pd.DataFrame, covariate_cols: List[str] = COVARIATE_COLS) -> "JointCausalModel":
        """Fit all 4 R-learner CATE models and baseline outcome predictors."""
        X = df[covariate_cols]
        pp = df["peak_pay"].to_numpy(dtype=float)
        br = df["batch_rate"].to_numpy(dtype=float)
        pp_t = self.transform_peak_pay(pp)
        br_t = self.transform_batch_rate(br)

        dur = df["delivery_duration"].to_numpy(dtype=float)
        cost = df["total_cost"].to_numpy(dtype=float)

        # Include the orthogonal lever in nuisance X so residualization adjusts for it
        X_nuis_pp = X.copy()
        X_nuis_pp["other_lever"] = br_t
        X_nuis_br = X.copy()
        X_nuis_br["other_lever"] = pp_t

        specs = {
            "pp_duration_savings": (pp_t, -dur, X_nuis_pp),
            "pp_cost_increase": (pp, cost, X_nuis_pp),
            "br_duration_degradation": (br_t, dur, X_nuis_br),
            "br_cost_savings": (br_t, -cost, X_nuis_br),
        }

        for name, (T_vec, Y_vec, X_nuis) in specs.items():
            learner = RLearnerLGBM(
                n_folds=self.n_folds,
                softplus_beta=self.softplus_beta,
                enforce_non_negative=self.enforce_non_negative,
                outcome_params=self.lgb_params,
                propensity_params=self.lgb_params,
                effect_params=self.lgb_params,
                random_state=self.random_state,
            )
            learner.fit(X, T_vec, Y_vec, X_nuisance=X_nuis)
            self.models[name] = learner

        # Fit baseline outcome models on covariates + treatments, then evaluate at (0, 0)
        X_full = X.copy()
        X_full["peak_pay"] = pp
        X_full["batch_rate"] = br
        base_params = {
            "num_leaves": 31,
            "learning_rate": 0.05,
            "n_estimators": 200,
            "min_data_in_leaf": 50,
            "verbose": -1,
            "random_state": self.random_state,
        }
        self.base_duration_model = lgb.LGBMRegressor(**base_params).fit(X_full, dur)
        self.base_cost_model = lgb.LGBMRegressor(**base_params).fit(X_full, cost)
        return self

    def predict_cates(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict all 4 non-negative CATE components for each unit."""
        return pd.DataFrame(
            {name: model.predict(X) for name, model in self.models.items()},
            index=X.index,
        )

    def predict_outcomes(
        self,
        X: pd.DataFrame,
        peak_pay: np.ndarray,
        batch_rate: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict counterfactual (delivery_duration, total_cost) at given (pp, br)."""
        if self.base_duration_model is None or self.base_cost_model is None:
            raise RuntimeError("JointCausalModel must be fitted first.")

        X_zero = X.copy()
        X_zero["peak_pay"] = 0.0
        X_zero["batch_rate"] = 0.0
        base_dur = self.base_duration_model.predict(X_zero)
        base_cost = self.base_cost_model.predict(X_zero)

        cates = self.predict_cates(X)
        pp_t = self.transform_peak_pay(np.asarray(peak_pay, dtype=float))
        br_t = self.transform_batch_rate(np.asarray(batch_rate, dtype=float))

        pred_dur = (
            base_dur
            - cates["pp_duration_savings"].to_numpy() * pp_t
            + cates["br_duration_degradation"].to_numpy() * br_t
        )
        pred_cost = (
            base_cost
            + cates["pp_cost_increase"].to_numpy() * np.asarray(peak_pay, dtype=float)
            - cates["br_cost_savings"].to_numpy() * br_t
        )
        return np.maximum(pred_dur, 5.0), np.maximum(pred_cost, 1.0)
