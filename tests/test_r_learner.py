"""Tests for R-Learner with LightGBM and Softplus constraint."""

import numpy as np
from src.data.simulator import COVARIATE_COLS, MarketplaceSimulator
from src.models.r_learner import JointCausalModel, RLearnerLGBM, softplus


def test_softplus_non_negativity():
    vals = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
    out = softplus(vals, beta=1.0)
    assert np.all(out > 0.0)
    assert np.isclose(softplus(0.0, beta=1.0), np.log(2.0))


def test_r_learner_enforces_non_negative_cate():
    sim = MarketplaceSimulator(seed=42)
    df = sim.generate_ab_data(n_units=1200)
    X = df[COVARIATE_COLS]
    T = JointCausalModel.transform_peak_pay(df["peak_pay"].to_numpy())
    Y = -df["delivery_duration"].to_numpy()

    model = RLearnerLGBM(
        n_folds=3,
        enforce_non_negative=True,
        outcome_params={"n_estimators": 50, "num_leaves": 16, "min_data_in_leaf": 30, "verbose": -1},
        propensity_params={"n_estimators": 50, "num_leaves": 16, "min_data_in_leaf": 30, "verbose": -1},
        effect_params={"n_estimators": 60, "num_leaves": 16, "min_data_in_leaf": 30, "verbose": -1},
    ).fit(X, T, Y)

    preds = model.predict(X)
    assert preds.shape == (len(df),)
    assert np.all(preds >= 0.0)
    imp = model.nuisance_feature_importance()
    assert len(imp) == len(COVARIATE_COLS)


def test_joint_causal_model_recovers_rct_better_than_obs():
    sim = MarketplaceSimulator(seed=99)
    df_rct = sim.generate_ab_data(n_units=2500)
    df_obs = sim.generate_observational_data(n_units=2500)
    df_hold = sim.generate_ab_data(n_units=1000)

    fast_lgb = {"n_estimators": 80, "num_leaves": 20, "min_data_in_leaf": 40}
    rct_model = JointCausalModel(n_folds=3, lgb_params=fast_lgb, random_state=99).fit(df_rct)
    obs_model = JointCausalModel(n_folds=3, lgb_params=fast_lgb, random_state=99).fit(df_obs)

    true_tau = df_hold["tau_pp_duration_savings"].to_numpy()
    pred_rct = rct_model.predict_cates(df_hold[COVARIATE_COLS])["pp_duration_savings"].to_numpy()
    pred_obs = obs_model.predict_cates(df_hold[COVARIATE_COLS])["pp_duration_savings"].to_numpy()

    rmse_rct = np.sqrt(np.mean((pred_rct - true_tau) ** 2))
    rmse_obs = np.sqrt(np.mean((pred_obs - true_tau) ** 2))
    assert rmse_rct < rmse_obs
