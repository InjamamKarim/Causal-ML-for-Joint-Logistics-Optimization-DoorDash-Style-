"""Causal-specific evaluation metrics: Qini, AUUC, and CATE calibration."""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd
from sklift.metrics import qini_auc_score, uplift_auc_score


def _continuous_qini_auuc(
    y: np.ndarray,
    uplift: np.ndarray,
    t: np.ndarray,
) -> Dict[str, float]:
    """Compute Qini coefficient and AUUC for continuous or binary outcomes.

    Sorts units by descending predicted CATE, computes cumulative incremental
    outcome difference (treated vs. control scaled to treated count), and
    integrates the area between the model curve and the random-targeting line.
    """
    order = np.argsort(-uplift, kind="mergesort")
    y_ord = y[order]
    t_ord = t[order]

    n_t = np.cumsum(t_ord == 1).astype(float)
    n_c = np.cumsum(t_ord == 0).astype(float)
    y_t = np.cumsum(np.where(t_ord == 1, y_ord, 0.0))
    y_c = np.cumsum(np.where(t_ord == 0, y_ord, 0.0))

    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(n_c > 0, y_t - y_c * (n_t / n_c), 0.0)

    n = len(y)
    total_gain = gain[-1]
    x_frac = np.arange(1, n + 1, dtype=float) / n
    random_curve = total_gain * x_frac

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    qini_area = float(trapz_fn(gain - random_curve, x_frac))
    auuc = float(trapz_fn(gain, x_frac))

    scale = max(abs(total_gain), 1.0)
    return {
        "qini": qini_area / scale,
        "auuc": auuc / scale,
    }


def compute_qini_auuc(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment_binary: np.ndarray,
) -> Dict[str, float]:
    """Compute Qini coefficient and AUUC (uses scikit-uplift for binary y, continuous Qini otherwise)."""
    y = np.asarray(y_true, dtype=float).ravel()
    u = np.asarray(uplift_pred, dtype=float).ravel()
    t = np.asarray(treatment_binary, dtype=int).ravel()

    unique_y = np.unique(y)
    if len(unique_y) <= 2 and np.all(np.isin(unique_y, [0.0, 1.0])):
        qini = float(qini_auc_score(y_true=y.astype(int), uplift=u, treatment=t))
        auuc = float(uplift_auc_score(y_true=y.astype(int), uplift=u, treatment=t))
        return {"qini": qini, "auuc": auuc}

    return _continuous_qini_auuc(y, u, t)


def compute_cate_calibration(
    y_true: np.ndarray,
    t_true: np.ndarray,
    tau_pred: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compare predicted CATE vs. observed treatment effect across predicted deciles.

    Within each bin, the observed effect is estimated via centered OLS slope
    cov(Y, T) / var(T), which is unbiased in holdout RCT data.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    t = np.asarray(t_true, dtype=float).ravel()
    tau = np.asarray(tau_pred, dtype=float).ravel()

    df = pd.DataFrame({"y": y, "t": t, "tau_pred": tau})
    df["decile"] = pd.qcut(df["tau_pred"].rank(method="first"), q=n_bins, labels=False) + 1

    rows = []
    for dec, grp in df.groupby("decile"):
        t_c = grp["t"].to_numpy() - grp["t"].mean()
        y_c = grp["y"].to_numpy() - grp["y"].mean()
        denom = float(np.sum(t_c ** 2))
        obs_effect = float(np.sum(t_c * y_c) / denom) if denom > 1e-8 else 0.0
        rows.append(
            {
                "decile": int(dec),
                "n_units": int(len(grp)),
                "mean_pred_cate": float(grp["tau_pred"].mean()),
                "observed_effect": obs_effect,
            }
        )

    return pd.DataFrame(rows)
