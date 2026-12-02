"""End-to-end Causal ML & Joint Logistics Optimization Pipeline."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig, load_config
from src.data.simulator import COVARIATE_COLS, MarketplaceSimulator
from src.evaluation.hypothesis_tests import (
    bootstrap_qini_auuc_ci,
    paired_bootstrap_policy_test,
    permutation_placebo_test,
)
from src.evaluation.metrics import compute_cate_calibration
from src.evaluation.robustness import (
    negative_control_test,
    run_dowhy_refutation,
    subgroup_consistency_check,
)
from src.explainability.xai import (
    compute_shap_explanation,
    plot_qini_and_uplift,
    plot_response_surface,
    plot_shap_summary,
    plot_shap_waterfall,
    plot_uplift_deciles,
)
from src.models.r_learner import JointCausalModel
from src.models.tuning import tune_r_learner_params
from src.optimization.joint_optimizer import (
    build_response_surfaces,
    constant_effect_policy,
    evaluate_policy_on_truth,
    legacy_heuristic_policy,
    solve_joint_milp,
)


def run_pipeline(cfg: PipelineConfig, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data Generation (RCT A/B + Switchback + Observational + Holdout RCT)
    sim = MarketplaceSimulator(
        peak_pay_levels=cfg.data.peak_pay_levels,
        batch_rate_levels=cfg.data.batch_rate_levels,
        seed=cfg.seed,
    )
    df_ab = sim.generate_ab_data(cfg.data.n_ab_units)
    df_sb = sim.generate_switchback_data(
        cfg.data.n_switchback_units,
        n_clusters=cfg.data.switchback_clusters,
        carryover_strength=cfg.data.carryover_strength,
    )
    df_obs = sim.generate_observational_data(cfg.data.n_obs_units)
    df_holdout = sim.generate_ab_data(cfg.data.n_holdout_rct_units)

    df_rct_train = pd.concat([df_ab, df_sb], ignore_index=True)

    # 2. Optional Optuna TPE Hyperparameter Tuning
    lgb_params = {
        "num_leaves": cfg.model.num_leaves,
        "learning_rate": cfg.model.learning_rate,
        "feature_fraction": cfg.model.feature_fraction,
        "min_data_in_leaf": cfg.model.min_data_in_leaf,
        "n_estimators": cfg.model.n_estimators,
    }
    if cfg.tuning.enabled and cfg.tuning.n_trials > 0:
        pp_t = JointCausalModel.transform_peak_pay(df_rct_train["peak_pay"].to_numpy())
        X_nuis = df_rct_train[COVARIATE_COLS].copy()
        X_nuis["other_lever"] = JointCausalModel.transform_batch_rate(df_rct_train["batch_rate"].to_numpy())
        tuned = tune_r_learner_params(
            X=df_rct_train[COVARIATE_COLS],
            T=pp_t,
            Y=-df_rct_train["delivery_duration"].to_numpy(),
            X_nuisance=X_nuis,
            n_trials=cfg.tuning.n_trials,
            timeout_seconds=cfg.tuning.timeout_seconds,
            n_folds=3,
            softplus_beta=cfg.model.softplus_beta,
            enforce_non_negative=cfg.model.enforce_non_negative,
            random_state=cfg.seed,
        )
        lgb_params.update(tuned)

    # 3. Train RCT-based JointCausalModel vs. Observational-only comparison
    rct_model = JointCausalModel(
        n_folds=cfg.model.n_folds,
        softplus_beta=cfg.model.softplus_beta,
        enforce_non_negative=cfg.model.enforce_non_negative,
        lgb_params=lgb_params,
        random_state=cfg.seed,
    ).fit(df_rct_train)

    obs_model = JointCausalModel(
        n_folds=cfg.model.n_folds,
        softplus_beta=cfg.model.softplus_beta,
        enforce_non_negative=cfg.model.enforce_non_negative,
        lgb_params=lgb_params,
        random_state=cfg.seed,
    ).fit(df_obs)

    # 4. Causal Evaluation on Holdout RCT
    X_hold = df_holdout[COVARIATE_COLS]
    cates_rct = rct_model.predict_cates(X_hold)
    cates_obs = obs_model.predict_cates(X_hold)

    # Compare CATE RMSE against true structural CATE
    true_pp_dur = df_holdout["tau_pp_duration_savings"].to_numpy()
    rct_cate_rmse = float(np.sqrt(np.mean((cates_rct["pp_duration_savings"] - true_pp_dur) ** 2)))
    obs_cate_rmse = float(np.sqrt(np.mean((cates_obs["pp_duration_savings"] - true_pp_dur) ** 2)))

    # Qini & AUUC on binary treatment split (peak_pay >= 2.0 vs < 2.0) for duration savings
    t_bin = (df_holdout["peak_pay"].to_numpy() >= 2.0).astype(int)
    # Outcome: duration savings relative to holdout mean (higher = better delivery speed)
    y_speed = -df_holdout["delivery_duration"].to_numpy()
    tau_pp_pred = cates_rct["pp_duration_savings"].to_numpy()

    qini_ci = bootstrap_qini_auuc_ci(
        y_true=y_speed,
        uplift_pred=tau_pp_pred,
        treatment_binary=t_bin,
        n_bootstrap=cfg.evaluation.n_bootstrap,
        alpha=cfg.evaluation.alpha,
        seed=cfg.seed,
    )

    # Calibration across deciles
    pp_t_hold = JointCausalModel.transform_peak_pay(df_holdout["peak_pay"].to_numpy())
    calib_df = compute_cate_calibration(y_true=y_speed, t_true=pp_t_hold, tau_pred=tau_pp_pred, n_bins=10)

    # Permutation placebo test
    perm_res = permutation_placebo_test(
        X_train=df_rct_train[COVARIATE_COLS].iloc[:3000],
        T_train=JointCausalModel.transform_peak_pay(df_rct_train["peak_pay"].iloc[:3000].to_numpy()),
        Y_train=-df_rct_train["delivery_duration"].iloc[:3000].to_numpy(),
        X_val=X_hold,
        T_val_binary=t_bin,
        Y_val=y_speed,
        n_permutations=cfg.evaluation.n_permutations,
        seed=cfg.seed,
    )

    # Negative control outcome test
    neg_ctrl_res = negative_control_test(
        X=X_hold,
        T=df_holdout["peak_pay"].to_numpy(),
        neg_control_y=df_holdout["negative_control_engagement"].to_numpy(),
        seed=cfg.seed,
    )

    # DoWhy Refutation Suite
    dowhy_res = run_dowhy_refutation(
        df=df_holdout.iloc[:2000],
        treatment_col="peak_pay",
        outcome_col="delivery_duration",
        covariate_cols=COVARIATE_COLS,
        num_simulations=20,
    )

    # Subgroup consistency
    subgroup_df = subgroup_consistency_check(df_holdout, tau_pp_pred)

    # 5. Joint Constrained MILP Optimization on Holdout Units (use 500 units for fast MILP)
    opt_units = df_holdout.iloc[:500].copy()
    X_opt = opt_units[COVARIATE_COLS]

    dur_surf, cost_surf, actions = build_response_surfaces(
        rct_model,
        X_opt,
        cfg.data.peak_pay_levels,
        cfg.data.batch_rate_levels,
    )
    # Set SLA cap to legacy heuristic's mean duration (or config cap, whichever is feasible)
    leg_pp, leg_br = legacy_heuristic_policy(opt_units, cfg.data.peak_pay_levels, cfg.data.batch_rate_levels)
    leg_truth = evaluate_policy_on_truth(opt_units, leg_pp, leg_br)

    sla_cap = min(cfg.optimization.sla_duration_cap_minutes, leg_truth["mean_duration"])
    causal_opt = solve_joint_milp(
        dur_surface=dur_surf,
        cost_surface=cost_surf,
        actions=actions,
        sla_duration_cap=sla_cap,
        budget_per_unit=cfg.optimization.total_incentive_budget_per_unit,
    )
    const_opt = constant_effect_policy(
        model=rct_model,
        X=X_opt,
        peak_pay_levels=cfg.data.peak_pay_levels,
        batch_rate_levels=cfg.data.batch_rate_levels,
        sla_duration_cap=sla_cap,
        budget_per_unit=cfg.optimization.total_incentive_budget_per_unit,
    )

    causal_truth = evaluate_policy_on_truth(opt_units, causal_opt.peak_pay, causal_opt.batch_rate)
    const_truth = evaluate_policy_on_truth(opt_units, const_opt.peak_pay, const_opt.batch_rate)

    # Paired bootstrap test on simulated policy cost & duration
    from src.data.simulator import compute_true_outcomes
    truth_causal_df = compute_true_outcomes(X_opt, causal_opt.peak_pay, causal_opt.batch_rate, rng=None)
    truth_const_df = compute_true_outcomes(X_opt, const_opt.peak_pay, const_opt.batch_rate, rng=None)
    truth_leg_df = compute_true_outcomes(X_opt, leg_pp, leg_br, rng=None)

    paired_vs_const = paired_bootstrap_policy_test(
        truth_causal_df["total_cost"].to_numpy(),
        truth_const_df["total_cost"].to_numpy(),
        truth_causal_df["delivery_duration"].to_numpy(),
        truth_const_df["delivery_duration"].to_numpy(),
        n_bootstrap=cfg.evaluation.n_bootstrap,
        alpha=cfg.evaluation.alpha,
        seed=cfg.seed,
    )
    paired_vs_legacy = paired_bootstrap_policy_test(
        truth_causal_df["total_cost"].to_numpy(),
        truth_leg_df["total_cost"].to_numpy(),
        truth_causal_df["delivery_duration"].to_numpy(),
        truth_leg_df["delivery_duration"].to_numpy(),
        n_bootstrap=cfg.evaluation.n_bootstrap,
        alpha=cfg.evaluation.alpha,
        seed=cfg.seed,
    )

    # 6. XAI & Stakeholder Visuals
    shap_exp = compute_shap_explanation(rct_model.models["pp_duration_savings"], X_hold, max_samples=800)
    plot_shap_summary(shap_exp, plots_dir / "shap_summary_pp_duration.png")
    plot_shap_waterfall(
        shap_exp,
        unit_idx=0,
        save_path=plots_dir / "shap_waterfall_unit0.png",
        title="Unit 0 CATE Waterfall (Peak Pay -> Duration Savings)",
    )
    plot_qini_and_uplift(y_speed, tau_pp_pred, t_bin, plots_dir, prefix="pp_duration_savings")
    plot_uplift_deciles(calib_df, plots_dir / "cate_calibration_deciles.png")
    plot_response_surface(
        rct_model,
        X_hold.iloc[[0]],
        cfg.data.peak_pay_levels,
        cfg.data.batch_rate_levels,
        plots_dir / "response_surface_unit0.png",
    )

    # Save artifacts for dashboard and inspection
    with open(output_dir / "joint_causal_model.pkl", "wb") as f:
        pickle.dump(rct_model, f)
    df_holdout.iloc[:500].to_csv(output_dir / "holdout_sample.csv", index=False)
    calib_df.to_csv(output_dir / "cate_calibration.csv", index=False)
    subgroup_df.to_csv(output_dir / "subgroup_consistency.csv", index=False)
    rct_model.models["pp_duration_savings"].nuisance_feature_importance().to_csv(
        output_dir / "nuisance_importance.csv", index=False
    )

    report = {
        "tuned_lgb_params": lgb_params,
        "confounding_comparison": {
            "rct_cate_rmse": rct_cate_rmse,
            "observational_cate_rmse": obs_cate_rmse,
        },
        "qini_auuc": qini_ci,
        "permutation_placebo_test": perm_res,
        "negative_control_test": neg_ctrl_res,
        "dowhy_refutation": dowhy_res,
        "policy_simulation": {
            "sla_cap_minutes": sla_cap,
            "causal_milp": causal_truth,
            "constant_effect_milp": const_truth,
            "legacy_heuristic": leg_truth,
            "paired_bootstrap_vs_constant": paired_vs_const,
            "paired_bootstrap_vs_legacy": paired_vs_legacy,
        },
    }
    with open(output_dir / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DoorDash-style Causal ML Logistics Pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--fast", action="store_true", help="Fast mode (skip Optuna, fewer permutations/bootstraps)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.fast:
        cfg.tuning.enabled = False
        cfg.evaluation.n_bootstrap = 200
        cfg.evaluation.n_permutations = 20

    report = run_pipeline(cfg, Path(args.output_dir))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
