"""Constrained Integer Program (MILP) for Joint Supply & Assignment Optimization.

Replaces independent target-based heuristics with a unified MILP that jointly
selects (peak_pay, batch_rate) for every geo/time unit using causal ML response
surfaces, minimizing total cost subject to delivery-duration SLA and budget constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from src.data.simulator import COVARIATE_COLS, compute_true_outcomes
from src.models.r_learner import JointCausalModel


@dataclass
class OptimizationResult:
    """Result of a joint (peak_pay, batch_rate) policy assignment."""

    peak_pay: np.ndarray
    batch_rate: np.ndarray
    pred_duration: np.ndarray
    pred_cost: np.ndarray
    solver_status: int
    solver_message: str

    @property
    def mean_duration(self) -> float:
        return float(np.mean(self.pred_duration))

    @property
    def mean_cost(self) -> float:
        return float(np.mean(self.pred_cost))

    @property
    def mean_peak_pay(self) -> float:
        return float(np.mean(self.peak_pay))

    @property
    def mean_batch_rate(self) -> float:
        return float(np.mean(self.batch_rate))


def build_response_surfaces(
    model: JointCausalModel,
    X: pd.DataFrame,
    peak_pay_levels: List[float],
    batch_rate_levels: List[float],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    """Evaluate predicted (duration, cost) across all (peak_pay, batch_rate) pairs.

    Returns:
        dur_surface: shape (n_units, n_actions)
        cost_surface: shape (n_units, n_actions)
        actions: list of (peak_pay, batch_rate) tuples of length n_actions
    """
    actions = [(pp, br) for pp in peak_pay_levels for br in batch_rate_levels]
    n_units = len(X)
    n_actions = len(actions)
    dur_surface = np.zeros((n_units, n_actions), dtype=float)
    cost_surface = np.zeros((n_units, n_actions), dtype=float)

    for k, (pp, br) in enumerate(actions):
        pp_arr = np.full(n_units, pp, dtype=float)
        br_arr = np.full(n_units, br, dtype=float)
        d_pred, c_pred = model.predict_outcomes(X, pp_arr, br_arr)
        dur_surface[:, k] = d_pred
        cost_surface[:, k] = c_pred

    return dur_surface, cost_surface, actions


def solve_joint_milp(
    dur_surface: np.ndarray,
    cost_surface: np.ndarray,
    actions: List[Tuple[float, float]],
    sla_duration_cap: float,
    budget_per_unit: Optional[float] = None,
) -> OptimizationResult:
    """Solve the constrained binary integer program over geo/time units.

    min  sum_{u,k} cost_surface[u, k] * z_{u, k}
    s.t. sum_k z_{u, k} = 1                         for all u
         (1/N) sum_{u,k} dur_surface[u, k] * z_{u,k} <= sla_duration_cap
         (1/N) sum_{u,k} pp_k * z_{u,k} <= budget_per_unit  (if provided)
         z_{u, k} in {0, 1}
    """
    n_units, n_actions = cost_surface.shape
    n_vars = n_units * n_actions

    c = cost_surface.ravel()
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=0.0, ub=1.0)

    # Row 0..n_units-1: one-hot assignment per unit
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    for u in range(n_units):
        base = u * n_actions
        for k in range(n_actions):
            rows.append(u)
            cols.append(base + k)
            vals.append(1.0)

    # Row n_units: global average delivery duration <= sla_duration_cap
    sla_row = n_units
    for u in range(n_units):
        base = u * n_actions
        for k in range(n_actions):
            rows.append(sla_row)
            cols.append(base + k)
            vals.append(dur_surface[u, k] / n_units)

    n_constraints = n_units + 1
    lb = np.concatenate([np.ones(n_units), [-np.inf]])
    ub = np.concatenate([np.ones(n_units), [sla_duration_cap]])

    # Optional budget constraint
    if budget_per_unit is not None:
        bud_row = n_constraints
        pp_vec = np.array([a[0] for a in actions], dtype=float)
        for u in range(n_units):
            base = u * n_actions
            for k in range(n_actions):
                rows.append(bud_row)
                cols.append(base + k)
                vals.append(pp_vec[k] / n_units)
        n_constraints += 1
        lb = np.concatenate([lb, [-np.inf]])
        ub = np.concatenate([ub, [budget_per_unit]])

    A = coo_matrix((vals, (rows, cols)), shape=(n_constraints, n_vars)).tocsc()
    constraints = LinearConstraint(A, lb=lb, ub=ub)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success:
        # Graceful fallback if SLA cap is slightly tighter than minimum achievable duration
        best_dur_idx = np.argmin(dur_surface, axis=1)
        chosen_idx = best_dur_idx
        status = int(res.status)
        msg = f"Infeasible under SLA={sla_duration_cap:.2f}; fell back to min-duration policy. ({res.message})"
    else:
        z = np.round(res.x).astype(int).reshape(n_units, n_actions)
        chosen_idx = np.argmax(z, axis=1)
        status = int(res.status)
        msg = res.message

    chosen_pp = np.array([actions[k][0] for k in chosen_idx], dtype=float)
    chosen_br = np.array([actions[k][1] for k in chosen_idx], dtype=float)
    chosen_dur = dur_surface[np.arange(n_units), chosen_idx]
    chosen_cost = cost_surface[np.arange(n_units), chosen_idx]

    return OptimizationResult(
        peak_pay=chosen_pp,
        batch_rate=chosen_br,
        pred_duration=chosen_dur,
        pred_cost=chosen_cost,
        solver_status=status,
        solver_message=msg,
    )


def legacy_heuristic_policy(
    df: pd.DataFrame,
    peak_pay_levels: List[float],
    batch_rate_levels: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate DoorDash's legacy independent target-based heuristic policy.

    - Supply system sets peak pay purely from static undersupply thresholds.
    - Assignment system sets batch rate purely from Dasher density & traffic.
    """
    u = df["undersupply_severity"].to_numpy()
    d = df["dasher_density"].to_numpy()
    t = df["traffic_index"].to_numpy()

    pp_levels = sorted(peak_pay_levels)
    br_levels = sorted(batch_rate_levels)

    # Static utilization-target thresholds
    pp_idx = np.where(u > 0.65, len(pp_levels) - 1, np.where(u > 0.45, min(2, len(pp_levels) - 1), 0))
    peak_pay = np.array([pp_levels[i] for i in pp_idx], dtype=float)

    # Independent batching heuristic
    br_score = np.where((d > 8.0) & (t < 1.3), len(br_levels) - 1, np.where(d > 5.0, min(2, len(br_levels) - 1), 1))
    br_idx = np.clip(br_score, 0, len(br_levels) - 1)
    batch_rate = np.array([br_levels[i] for i in br_idx], dtype=float)

    return peak_pay, batch_rate


def constant_effect_policy(
    model: JointCausalModel,
    X: pd.DataFrame,
    peak_pay_levels: List[float],
    batch_rate_levels: List[float],
    sla_duration_cap: float,
    budget_per_unit: Optional[float] = None,
) -> OptimizationResult:
    """Baseline optimizer using homogeneous (constant) ATE instead of unit-level CATE."""
    cates = model.predict_cates(X)
    mean_cates = cates.mean(axis=0)

    X_zero = X.copy()
    X_zero["peak_pay"] = 0.0
    X_zero["batch_rate"] = 0.0
    base_dur = model.base_duration_model.predict(X_zero)
    base_cost = model.base_cost_model.predict(X_zero)

    actions = [(pp, br) for pp in peak_pay_levels for br in batch_rate_levels]
    n_units = len(X)
    n_actions = len(actions)
    dur_surface = np.zeros((n_units, n_actions), dtype=float)
    cost_surface = np.zeros((n_units, n_actions), dtype=float)

    for k, (pp, br) in enumerate(actions):
        pp_t = model.transform_peak_pay(np.full(n_units, pp))
        br_t = model.transform_batch_rate(np.full(n_units, br))
        dur_surface[:, k] = np.maximum(
            base_dur
            - mean_cates["pp_duration_savings"] * pp_t
            + mean_cates["br_duration_degradation"] * br_t,
            5.0,
        )
        cost_surface[:, k] = np.maximum(
            base_cost
            + mean_cates["pp_cost_increase"] * pp
            - mean_cates["br_cost_savings"] * br_t,
            1.0,
        )

    return solve_joint_milp(
        dur_surface=dur_surface,
        cost_surface=cost_surface,
        actions=actions,
        sla_duration_cap=sla_duration_cap,
        budget_per_unit=budget_per_unit,
    )


def evaluate_policy_on_truth(
    df: pd.DataFrame,
    peak_pay: np.ndarray,
    batch_rate: np.ndarray,
    covariate_cols: List[str] = COVARIATE_COLS,
) -> Dict[str, float]:
    """Evaluate any (peak_pay, batch_rate) policy on the ground-truth structural model."""
    truth = compute_true_outcomes(df[covariate_cols], peak_pay, batch_rate, rng=None)
    return {
        "mean_duration": float(truth["delivery_duration"].mean()),
        "mean_cost": float(truth["total_cost"].mean()),
        "mean_peak_pay": float(np.mean(peak_pay)),
        "mean_batch_rate": float(np.mean(batch_rate)),
    }
