"""Interactive Streamlit Dashboard for Causal ML Joint Logistics Optimization."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.simulator import COVARIATE_COLS

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

st.set_page_config(
    page_title="Causal ML Joint Logistics Optimizer",
    page_icon="🚚",
    layout="wide",
)

st.title("Causal ML for Joint Logistics Optimization (DoorDash-Style)")
st.markdown(
    "Unified **R-Learner (LightGBM + Softplus)** causal estimation feeding a **Constrained MILP** "
    "for joint **Peak Pay** & **Batch Rate** optimization."
)

if not (ARTIFACTS_DIR / "metrics_report.json").exists():
    st.warning(
        "No pipeline artifacts found in `artifacts/`. Run `python scripts/run_pipeline.py --fast` first."
    )
    st.stop()

with open(ARTIFACTS_DIR / "metrics_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

with open(ARTIFACTS_DIR / "joint_causal_model.pkl", "rb") as f:
    model = pickle.load(f)

holdout_df = pd.read_csv(ARTIFACTS_DIR / "holdout_sample.csv")
calib_df = pd.read_csv(ARTIFACTS_DIR / "cate_calibration.csv")

# --- Executive Summary KPIs ---
st.header("1. Executive Policy & Causal Validation Summary")
col1, col2, col3, col4 = st.columns(4)
qini = report["qini_auuc"]
pol = report["policy_simulation"]
col1.metric("Holdout Qini (95% CI)", f"{qini['qini']:.3f}", f"[{qini['qini_ci_low']:.3f}, {qini['qini_ci_high']:.3f}]")
col2.metric("Permutation Placebo p-val", f"{report['permutation_placebo_test']['p_value']:.4f}")
col3.metric(
    "Causal MILP Cost ($)",
    f"${pol['causal_milp']['mean_cost']:.2f}",
    f"{pol['paired_bootstrap_vs_legacy']['mean_cost_diff']:+.2f} vs Legacy",
    delta_color="inverse",
)
col4.metric(
    "Causal MILP Duration (min)",
    f"{pol['causal_milp']['mean_duration']:.2f}",
    f"{pol['paired_bootstrap_vs_legacy']['mean_duration_diff']:+.2f} vs Legacy",
    delta_color="inverse",
)

# --- Unit-Level Inspector ---
st.header("2. Geo/Time Unit Counterfactual Inspector")
unit_idx = st.slider("Select Geo/Time Unit Index", 0, len(holdout_df) - 1, 0)
unit_row = holdout_df.iloc[[unit_idx]]

c1, c2 = st.columns([1, 2])
with c1:
    st.subheader("Unit Covariates")
    st.dataframe(unit_row[COVARIATE_COLS].T.rename(columns={unit_row.index[0]: "Value"}))
    cates = model.predict_cates(unit_row[COVARIATE_COLS])
    st.subheader("Predicted Non-Negative CATEs")
    st.dataframe(cates.T.rename(columns={cates.index[0]: "tau(x)"}))

with c2:
    st.subheader("2D Counterfactual Policy Response Surface")
    pp_levels = [0.0, 1.0, 2.0, 3.0, 4.0]
    br_levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    dur_mat = np.zeros((len(pp_levels), len(br_levels)))
    cost_mat = np.zeros((len(pp_levels), len(br_levels)))
    for i, pp in enumerate(pp_levels):
        for j, br in enumerate(br_levels):
            d_p, c_p = model.predict_outcomes(unit_row[COVARIATE_COLS], np.array([pp]), np.array([br]))
            dur_mat[i, j] = d_p[0]
            cost_mat[i, j] = c_p[0]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Delivery Duration (min)", "Total Cost ($)"))
    fig.add_trace(
        go.Heatmap(
            z=dur_mat,
            x=[f"{int(b*100)}%" for b in br_levels],
            y=[f"${int(p)}" for p in pp_levels],
            colorscale="YlOrRd",
            text=np.round(dur_mat, 2),
            texttemplate="%{text}",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=cost_mat,
            x=[f"{int(b*100)}%" for b in br_levels],
            y=[f"${int(p)}" for p in pp_levels],
            colorscale="YlGnBu",
            text=np.round(cost_mat, 2),
            texttemplate="%{text}",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Batch Rate", row=1, col=1)
    fig.update_xaxes(title_text="Batch Rate", row=1, col=2)
    fig.update_yaxes(title_text="Peak Pay", row=1, col=1)
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

# --- SHAP & Calibration ---
st.header("3. Explainability, Calibration & DoWhy Refutation")
tab1, tab2, tab3 = st.tabs(["SHAP & Uplift Plots", "CATE Calibration", "DoWhy Refutation & Confounding"])

with tab1:
    p1, p2 = st.columns(2)
    if (ARTIFACTS_DIR / "plots" / "shap_summary_pp_duration.png").exists():
        p1.image(str(ARTIFACTS_DIR / "plots" / "shap_summary_pp_duration.png"), caption="Global SHAP Effect Modifiers")
    if (ARTIFACTS_DIR / "plots" / "pp_duration_savings_qini_curve.png").exists():
        p2.image(str(ARTIFACTS_DIR / "plots" / "pp_duration_savings_qini_curve.png"), caption="Qini Curve on Holdout RCT")

with tab2:
    st.dataframe(calib_df)
    if (ARTIFACTS_DIR / "plots" / "cate_calibration_deciles.png").exists():
        st.image(str(ARTIFACTS_DIR / "plots" / "cate_calibration_deciles.png"))

with tab3:
    st.subheader("RCT vs. Observational CATE RMSE (Confounding Bias Check)")
    st.json(report["confounding_comparison"])
    st.subheader("DoWhy Refutation Suite")
    st.json(report["dowhy_refutation"])
    st.subheader("Negative Control Outcome Test")
    st.json(report["negative_control_test"])
