"""Robustness checks: DoWhy refutation suite, negative control, and subgroup stability."""

from __future__ import annotations

from typing import Any, Dict, List
import warnings
import numpy as np
import pandas as pd
from dowhy import CausalModel

from src.data.simulator import COVARIATE_COLS
from src.models.r_learner import RLearnerLGBM


def run_dowhy_refutation(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariate_cols: List[str] = COVARIATE_COLS,
    num_simulations: int = 20,
) -> Dict[str, Any]:
    """Run DoWhy CausalModel identification + placebo_treatment & random_common_cause refuters."""
    cols = list(dict.fromkeys([treatment_col, outcome_col, *covariate_cols]))
    sub_df = df[cols].copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CausalModel(
            data=sub_df,
            treatment=treatment_col,
            outcome=outcome_col,
            common_causes=covariate_cols,
        )
        identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
        )

        ref_placebo = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute",
            num_simulations=num_simulations,
        )
        ref_rcc = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause",
            num_simulations=num_simulations,
        )

    def _extract(ref_obj: Any) -> Dict[str, Any]:
        p_val = None
        if hasattr(ref_obj, "refutation_result") and isinstance(ref_obj.refutation_result, dict):
            p_val = ref_obj.refutation_result.get("p_value")
        return {
            "estimated_effect": float(ref_obj.estimated_effect),
            "new_effect": float(ref_obj.new_effect),
            "p_value": float(p_val) if p_val is not None else None,
        }

    placebo_res = _extract(ref_placebo)
    rcc_res = _extract(ref_rcc)
    # Placebo new_effect should be near 0; random_common_cause new_effect should stay close to estimated_effect
    placebo_passed = abs(placebo_res["new_effect"]) < 0.25 * max(abs(placebo_res["estimated_effect"]), 1e-6)
    rcc_passed = abs(rcc_res["new_effect"] - rcc_res["estimated_effect"]) < 0.15 * max(abs(rcc_res["estimated_effect"]), 1e-6)

    return {
        "treatment": treatment_col,
        "outcome": outcome_col,
        "estimated_ate": float(estimate.value),
        "placebo_treatment_refuter": {**placebo_res, "passed": bool(placebo_passed)},
        "random_common_cause": {**rcc_res, "passed": bool(rcc_passed)},
    }


def negative_control_test(
    X: pd.DataFrame,
    T: np.ndarray,
    neg_control_y: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Verify treatment has near-zero estimated effect on an unrelated negative control outcome."""
    learner = RLearnerLGBM(
        n_folds=3,
        enforce_non_negative=False,
        outcome_params={"n_estimators": 80, "num_leaves": 16, "min_data_in_leaf": 50, "verbose": -1},
        propensity_params={"n_estimators": 80, "num_leaves": 16, "min_data_in_leaf": 50, "verbose": -1},
        effect_params={"n_estimators": 80, "num_leaves": 16, "min_data_in_leaf": 50, "verbose": -1},
        random_state=seed,
    )
    learner.fit(X, T, neg_control_y)
    tau_nc = learner.predict(X)
    mean_eff = float(np.mean(tau_nc))
    std_err = float(np.std(tau_nc) / np.sqrt(len(tau_nc)))
    # Check relative to outcome std
    y_std = float(np.std(neg_control_y))
    normalized_effect = abs(mean_eff) / max(y_std, 1e-6)
    return {
        "mean_estimated_effect": mean_eff,
        "std_error": std_err,
        "normalized_effect": normalized_effect,
        "passed": bool(normalized_effect < 0.05),
    }


def subgroup_consistency_check(df: pd.DataFrame, tau_pred: np.ndarray) -> pd.DataFrame:
    """Verify sign and magnitude stability of tau(x) across operational strata."""
    tmp = df.copy()
    tmp["tau_pred"] = tau_pred
    tmp["region_stratum"] = np.where(tmp["is_urban"] > 0.5, "Urban", "Suburban")
    med_density = tmp["dasher_density"].median()
    tmp["density_stratum"] = np.where(tmp["dasher_density"] >= med_density, "High Density", "Low Density")

    summary = (
        tmp.groupby(["region_stratum", "density_stratum"])["tau_pred"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    summary["all_non_negative"] = summary["min"] >= 0.0
    return summary
