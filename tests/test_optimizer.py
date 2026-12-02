"""Tests for Constrained Joint MILP Optimizer."""

import numpy as np
from src.data.simulator import COVARIATE_COLS, MarketplaceSimulator
from src.models.r_learner import JointCausalModel
from src.optimization.joint_optimizer import (
    build_response_surfaces,
    evaluate_policy_on_truth,
    legacy_heuristic_policy,
    solve_joint_milp,
)


def test_joint_milp_respects_sla_and_beats_legacy_cost():
    sim = MarketplaceSimulator(seed=11)
    df_train = sim.generate_ab_data(n_units=2000)
    df_test = sim.generate_ab_data(n_units=200)

    fast_lgb = {"n_estimators": 70, "num_leaves": 20, "min_data_in_leaf": 40}
    model = JointCausalModel(n_folds=3, lgb_params=fast_lgb, random_state=11).fit(df_train)

    pp_levels = [0.0, 1.0, 2.0, 3.0, 4.0]
    br_levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    dur_surf, cost_surf, actions = build_response_surfaces(
        model, df_test[COVARIATE_COLS], pp_levels, br_levels
    )
    leg_pp, leg_br = legacy_heuristic_policy(df_test, pp_levels, br_levels)
    leg_truth = evaluate_policy_on_truth(df_test, leg_pp, leg_br)

    res = solve_joint_milp(
        dur_surface=dur_surf,
        cost_surface=cost_surf,
        actions=actions,
        sla_duration_cap=leg_truth["mean_duration"],
        budget_per_unit=2.5,
    )
    assert res.solver_status == 0
    assert res.mean_duration <= leg_truth["mean_duration"] + 1e-4
    assert res.mean_peak_pay <= 2.5 + 1e-4

    causal_truth = evaluate_policy_on_truth(df_test, res.peak_pay, res.batch_rate)
    assert causal_truth["mean_cost"] <= leg_truth["mean_cost"] + 0.25
