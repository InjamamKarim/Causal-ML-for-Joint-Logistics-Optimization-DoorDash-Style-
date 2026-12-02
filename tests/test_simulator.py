"""Tests for the DoorDash-style Marketplace Simulator."""

import numpy as np
from src.data.simulator import COVARIATE_COLS, MarketplaceSimulator


def test_ab_and_switchback_shapes_and_columns():
    sim = MarketplaceSimulator(seed=123)
    df_ab = sim.generate_ab_data(n_units=500)
    df_sb = sim.generate_switchback_data(n_units=400, n_clusters=20)
    df_obs = sim.generate_observational_data(n_units=300)

    for df in (df_ab, df_sb, df_obs):
        for col in COVARIATE_COLS:
            assert col in df.columns
        assert "delivery_duration" in df.columns
        assert "total_cost" in df.columns
        assert "negative_control_engagement" in df.columns
        assert (df["delivery_duration"] >= 5.0).all()
        assert (df["total_cost"] >= 1.0).all()

    assert len(df_ab) == 500
    assert len(df_sb) == 400
    assert "cluster_id" in df_sb.columns
    assert len(df_obs) == 300


def test_ab_randomization_unconfounded():
    sim = MarketplaceSimulator(seed=7)
    df_ab = sim.generate_ab_data(n_units=2000)
    corr_u_pp = np.corrcoef(df_ab["undersupply_severity"], df_ab["peak_pay"])[0, 1]
    corr_d_br = np.corrcoef(df_ab["dasher_density"], df_ab["batch_rate"])[0, 1]
    assert abs(corr_u_pp) < 0.08
    assert abs(corr_d_br) < 0.08


def test_observational_data_has_confounding():
    sim = MarketplaceSimulator(seed=7)
    df_obs = sim.generate_observational_data(n_units=2000)
    corr_u_pp = np.corrcoef(df_obs["undersupply_severity"], df_obs["peak_pay"])[0, 1]
    assert corr_u_pp > 0.25
