"""Explainable AI (XAI) for Causal R-Learner Models and Policy Simulation."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklift.metrics import qini_curve, uplift_curve

from src.models.r_learner import JointCausalModel, RLearnerLGBM


def compute_shap_explanation(
    model: RLearnerLGBM,
    X: pd.DataFrame,
    max_samples: int = 1000,
) -> shap.Explanation:
    """Compute SHAP values on the LightGBM effect booster."""
    if model.effect_booster_ is None:
        raise RuntimeError("RLearnerLGBM must be fitted before computing SHAP.")
    X_sub = X.iloc[:max_samples].copy() if len(X) > max_samples else X.copy()
    explainer = shap.TreeExplainer(model.effect_booster_)
    return explainer(X_sub)


def plot_shap_summary(
    shap_exp: shap.Explanation,
    save_path: str | Path,
    title: str = "CATE Effect Modifiers (SHAP Summary)",
) -> Path:
    """Save a global SHAP beeswarm summary plot as PNG."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    shap.plots.beeswarm(shap_exp, show=False)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_shap_waterfall(
    shap_exp: shap.Explanation,
    unit_idx: int,
    save_path: str | Path,
    title: Optional[str] = None,
) -> Path:
    """Save a unit-level SHAP waterfall plot as PNG."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    shap.plots.waterfall(shap_exp[unit_idx], show=False)
    if title:
        plt.title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_qini_and_uplift(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment_binary: np.ndarray,
    save_dir: str | Path,
    prefix: str = "pp_duration_savings",
) -> Tuple[Path, Path]:
    """Export Qini and Uplift curves using scikit-uplift."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y_true, dtype=float).ravel()
    unique_y = np.unique(y_arr)
    if len(unique_y) <= 2 and np.all(np.isin(unique_y, [0.0, 1.0])):
        y_bin = y_arr.astype(int)
    else:
        # Binarize continuous outcome at median for scikit-uplift's binary curve plotter
        y_bin = (y_arr >= np.median(y_arr)).astype(int)

    qini_path = save_dir / f"{prefix}_qini_curve.png"
    x_q, y_q = qini_curve(y_true=y_bin, uplift=uplift_pred, treatment=treatment_binary)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x_q, y_q, label="R-Learner (LightGBM + Softplus)", color="#2563EB", linewidth=2)
    ax.plot([x_q[0], x_q[-1]], [y_q[0], y_q[-1]], linestyle="--", color="gray", label="Random")
    ax.set_title(f"Qini Curve — {prefix}", fontweight="bold")
    ax.set_xlabel("Number Targeted")
    ax.set_ylabel("Incremental Gain")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(qini_path, dpi=150)
    plt.close(fig)

    uplift_path = save_dir / f"{prefix}_uplift_curve.png"
    x_u, y_u = uplift_curve(y_true=y_bin, uplift=uplift_pred, treatment=treatment_binary)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x_u, y_u, label="R-Learner (LightGBM + Softplus)", color="#10B981", linewidth=2)
    ax.plot([x_u[0], x_u[-1]], [y_u[0], y_u[-1]], linestyle="--", color="gray", label="Random")
    ax.set_title(f"AUUC / Uplift Curve — {prefix}", fontweight="bold")
    ax.set_xlabel("Number Targeted")
    ax.set_ylabel("Cumulative Uplift")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(uplift_path, dpi=150)
    plt.close(fig)

    return qini_path, uplift_path


def plot_uplift_deciles(
    calib_df: pd.DataFrame,
    save_path: str | Path,
    title: str = "Holdout RCT CATE Calibration by Predicted Decile",
) -> Path:
    """Plot predicted vs. observed treatment effect across CATE deciles."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = calib_df["decile"].to_numpy()
    w = 0.35
    ax.bar(x - w / 2, calib_df["mean_pred_cate"], width=w, label="Predicted CATE", color="#2563EB")
    ax.bar(x + w / 2, calib_df["observed_effect"], width=w, label="Observed RCT Effect", color="#F59E0B")
    ax.set_xticks(x)
    ax.set_xlabel("Predicted CATE Decile (1 = Lowest, 10 = Highest)")
    ax.set_ylabel("Estimated Treatment Effect")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_response_surface(
    model: JointCausalModel,
    unit_row: pd.DataFrame,
    peak_pay_levels: List[float],
    batch_rate_levels: List[float],
    save_path: str | Path,
) -> Path:
    """Generate 2D counterfactual response surface heatmaps (Duration & Total Cost)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    dur_mat = np.zeros((len(peak_pay_levels), len(batch_rate_levels)))
    cost_mat = np.zeros((len(peak_pay_levels), len(batch_rate_levels)))

    for i, pp in enumerate(peak_pay_levels):
        for j, br in enumerate(batch_rate_levels):
            d_p, c_p = model.predict_outcomes(
                unit_row.iloc[[0]],
                np.array([pp]),
                np.array([br]),
            )
            dur_mat[i, j] = d_p[0]
            cost_mat[i, j] = c_p[0]

    pp_labels = [f"${p:.0f}" for p in peak_pay_levels]
    br_labels = [f"{int(round(b * 100))}%" for b in batch_rate_levels]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(
        dur_mat,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=br_labels,
        yticklabels=pp_labels,
        ax=axes[0],
    )
    axes[0].set_title("Predicted Delivery Duration (min)", fontweight="bold")
    axes[0].set_xlabel("Batch Rate")
    axes[0].set_ylabel("Peak Pay")

    sns.heatmap(
        cost_mat,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        xticklabels=br_labels,
        yticklabels=pp_labels,
        ax=axes[1],
    )
    axes[1].set_title("Predicted Total Cost ($)", fontweight="bold")
    axes[1].set_xlabel("Batch Rate")
    axes[1].set_ylabel("Peak Pay")

    fig.suptitle("Counterfactual 2D Policy Response Surface (Unit-Level)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
