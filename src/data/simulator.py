"""DoorDash-style marketplace data simulator for causal ML and joint optimization.

Generates:
1. Low-exposure A/B experimental data (unconfounded).
2. Multi-arm switchback experimental data (temporal cluster randomization with carryover).
3. Historical observational data (strategically confounded, including unmeasured confounding).
4. Ground-truth counterfactual surfaces for evaluation and policy simulation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

COVARIATE_COLS: List[str] = [
    "undersupply_severity",
    "dasher_density",
    "order_volume",
    "weather_severity",
    "traffic_index",
    "is_urban",
    "is_peak_hour",
    "distance_km",
]


def _generate_covariates(n_units: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample realistic geo/time-unit covariates."""
    is_urban = rng.binomial(1, 0.65, size=n_units).astype(float)
    is_peak_hour = rng.binomial(1, 0.45, size=n_units).astype(float)

    dasher_density = np.clip(
        rng.gamma(shape=3.0, scale=2.5, size=n_units) + 2.0 * is_urban,
        0.5,
        25.0,
    )
    order_volume = np.clip(
        rng.poisson(lam=35 + 25 * is_urban + 20 * is_peak_hour, size=n_units).astype(float),
        5.0,
        200.0,
    )
    undersupply_severity = np.clip(
        0.15 * (order_volume / (dasher_density * 4.0 + 1.0))
        + rng.beta(2.0, 5.0, size=n_units) * 0.8,
        0.02,
        1.0,
    )
    weather_severity = np.clip(rng.beta(1.5, 6.0, size=n_units), 0.0, 1.0)
    traffic_index = np.clip(
        0.7 + 0.4 * is_urban + 0.35 * is_peak_hour + 0.3 * weather_severity + rng.normal(0, 0.15, n_units),
        0.5,
        2.2,
    )
    distance_km = np.clip(
        4.5 - 1.5 * is_urban + rng.gamma(2.0, 1.2, size=n_units),
        1.0,
        15.0,
    )

    return pd.DataFrame(
        {
            "undersupply_severity": undersupply_severity,
            "dasher_density": dasher_density,
            "order_volume": order_volume,
            "weather_severity": weather_severity,
            "traffic_index": traffic_index,
            "is_urban": is_urban,
            "is_peak_hour": is_peak_hour,
            "distance_km": distance_km,
        }
    )


def compute_true_effects(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute ground-truth marginal/heterogeneous treatment effects per unit.

    Returns unit-level positive magnitudes:
    - tau_pp_duration_savings: minutes saved per $1 of peak pay (>= 0)
    - tau_pp_cost_increase: total cost ($) added per $1 of peak pay (>= 0)
    - tau_br_duration_degradation: minutes added per +0.10 (10pp) batch rate (>= 0)
    - tau_br_cost_savings: total cost ($) saved per +0.10 (10pp) batch rate (>= 0)
    """
    u = df["undersupply_severity"].to_numpy()
    d = df["dasher_density"].to_numpy()
    v = df["order_volume"].to_numpy()
    w = df["weather_severity"].to_numpy()
    t = df["traffic_index"].to_numpy()
    urb = df["is_urban"].to_numpy()
    pk = df["is_peak_hour"].to_numpy()

    # Peak pay helps most when undersupply is high and dasher density is low
    tau_pp_duration_savings = np.clip(
        0.35
        + 3.2 * np.maximum(u - 0.2, 0.0)
        + 0.8 * w
        + 0.4 * pk
        - 0.04 * np.minimum(d, 15.0),
        0.10,
        5.0,
    )

    # Peak pay cost per $1 scales with order volume (normalized per-order unit cost)
    # and mobilization inefficiency when dasher density is low
    tau_pp_cost_increase = np.clip(
        0.75 + 0.004 * v + 0.35 * u + 0.15 * (1.0 - urb),
        0.4,
        2.5,
    )

    # Batching degrades delivery duration more when traffic is high, distance is long, or suburban
    dist = df["distance_km"].to_numpy()
    tau_br_duration_degradation = np.clip(
        0.5 + 1.2 * t + 0.18 * dist + 0.6 * (1.0 - urb) - 0.03 * np.minimum(d, 15.0),
        0.3,
        6.0,
    )

    # Batching saves Dasher cost more in dense urban areas with high order volume
    tau_br_cost_savings = np.clip(
        0.4 + 0.012 * v + 0.5 * urb + 0.25 * pk,
        0.2,
        3.5,
    )

    return {
        "tau_pp_duration_savings": tau_pp_duration_savings,
        "tau_pp_cost_increase": tau_pp_cost_increase,
        "tau_br_duration_degradation": tau_br_duration_degradation,
        "tau_br_cost_savings": tau_br_cost_savings,
    }


def compute_true_outcomes(
    df: pd.DataFrame,
    peak_pay: np.ndarray,
    batch_rate: np.ndarray,
    noise_std_dur: float = 0.8,
    noise_std_cost: float = 0.35,
    carryover_pp: Optional[np.ndarray] = None,
    carryover_br: Optional[np.ndarray] = None,
    carryover_strength: float = 0.0,
    unmeasured_confounder: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Evaluate structural outcomes (delivery_duration, total_cost, negative_control)."""
    n = len(df)
    u = df["undersupply_severity"].to_numpy()
    d = df["dasher_density"].to_numpy()
    v = df["order_volume"].to_numpy()
    w = df["weather_severity"].to_numpy()
    t = df["traffic_index"].to_numpy()
    urb = df["is_urban"].to_numpy()
    pk = df["is_peak_hour"].to_numpy()
    dist = df["distance_km"].to_numpy()

    # Baseline outcomes at (peak_pay=0, batch_rate=0)
    base_duration = (
        18.0
        + 1.3 * dist
        + 4.0 * (t - 0.7)
        + 5.5 * u
        + 3.0 * w
        + 1.5 * pk
        - 0.15 * np.minimum(d, 15.0)
    )
    base_cost = (
        4.5
        + 0.45 * dist
        + 1.2 * u
        + 0.6 * w
        + 0.01 * v
        + 0.4 * (1.0 - urb)
    )

    effects = compute_true_effects(df)

    # Diminishing returns in peak_pay (sqrt-like saturation) and linear-ish batch_rate in 10pp units
    eff_pp = np.sqrt(np.maximum(peak_pay, 0.0) + 0.25) - 0.5
    # Normalize so eff_pp at 1.0 is ~0.618 -> scale by 1.35 for realistic magnitude
    eff_pp_scaled = 1.35 * eff_pp
    br_units = batch_rate / 0.10  # number of 10pp increments

    dur_change = (
        -effects["tau_pp_duration_savings"] * eff_pp_scaled
        + effects["tau_br_duration_degradation"] * br_units
    )
    cost_change = (
        effects["tau_pp_cost_increase"] * peak_pay
        - effects["tau_br_cost_savings"] * br_units
    )

    if carryover_strength > 0.0 and carryover_pp is not None and carryover_br is not None:
        dur_change += carryover_strength * (
            -0.5 * carryover_pp + 0.8 * (carryover_br / 0.10)
        )
        cost_change += carryover_strength * (
            0.3 * carryover_pp - 0.4 * (carryover_br / 0.10)
        )

    if unmeasured_confounder is not None:
        base_duration = base_duration + 2.5 * unmeasured_confounder
        base_cost = base_cost + 0.9 * unmeasured_confounder

    if rng is not None:
        eps_dur = rng.normal(0.0, noise_std_dur, size=n)
        eps_cost = rng.normal(0.0, noise_std_cost, size=n)
        eps_nc = rng.normal(0.0, 1.0, size=n)
    else:
        eps_dur = np.zeros(n)
        eps_cost = np.zeros(n)
        eps_nc = np.zeros(n)

    delivery_duration = np.maximum(base_duration + dur_change + eps_dur, 5.0)
    total_cost = np.maximum(base_cost + cost_change + eps_cost, 1.0)

    # Negative control outcome: unrelated app engagement score (unaffected by treatments)
    neg_control = 50.0 + 5.0 * urb + 0.08 * v + 3.0 * pk + eps_nc

    out = df.copy()
    out["peak_pay"] = peak_pay
    out["batch_rate"] = batch_rate
    out["base_duration"] = base_duration
    out["base_cost"] = base_cost
    out["delivery_duration"] = delivery_duration
    out["total_cost"] = total_cost
    out["negative_control_engagement"] = neg_control
    for k, val in effects.items():
        out[k] = val
    return out


class MarketplaceSimulator:
    """Simulates DoorDash-style experimental and observational marketplace datasets."""

    def __init__(
        self,
        peak_pay_levels: Optional[List[float]] = None,
        batch_rate_levels: Optional[List[float]] = None,
        seed: int = 42,
    ):
        self.peak_pay_levels = peak_pay_levels or [0.0, 1.0, 2.0, 3.0, 4.0]
        self.batch_rate_levels = batch_rate_levels or [0.1, 0.2, 0.3, 0.4, 0.5]
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate_ab_data(self, n_units: int = 8000) -> pd.DataFrame:
        """Low-exposure A/B test: randomized peak_pay and batch_rate."""
        df_cov = _generate_covariates(n_units, self.rng)
        peak_pay = self.rng.choice(self.peak_pay_levels, size=n_units)
        batch_rate = self.rng.choice(self.batch_rate_levels, size=n_units)
        df = compute_true_outcomes(df_cov, peak_pay, batch_rate, rng=self.rng)
        df["source"] = "ab_test"
        df["unit_id"] = [f"ab_{i}" for i in range(n_units)]
        return df

    def generate_switchback_data(
        self,
        n_units: int = 6000,
        n_clusters: int = 200,
        carryover_strength: float = 0.15,
    ) -> pd.DataFrame:
        """Multi-arm switchback experiment with temporal cluster randomization."""
        df_cov = _generate_covariates(n_units, self.rng)
        n_periods = max(1, n_units // n_clusters)
        cluster_ids = np.repeat(np.arange(n_clusters), n_periods)[:n_units]
        if len(cluster_ids) < n_units:
            pad = np.arange(n_units - len(cluster_ids)) % n_clusters
            cluster_ids = np.concatenate([cluster_ids, pad])

        peak_pay = np.zeros(n_units)
        batch_rate = np.zeros(n_units)
        carryover_pp = np.zeros(n_units)
        carryover_br = np.zeros(n_units)

        prev_pp = {c: 0.0 for c in range(n_clusters)}
        prev_br = {c: 0.2 for c in range(n_clusters)}

        for i in range(n_units):
            c = int(cluster_ids[i])
            pp = float(self.rng.choice(self.peak_pay_levels))
            br = float(self.rng.choice(self.batch_rate_levels))
            peak_pay[i] = pp
            batch_rate[i] = br
            carryover_pp[i] = prev_pp[c]
            carryover_br[i] = prev_br[c]
            prev_pp[c] = pp
            prev_br[c] = br

        df = compute_true_outcomes(
            df_cov,
            peak_pay,
            batch_rate,
            carryover_pp=carryover_pp,
            carryover_br=carryover_br,
            carryover_strength=carryover_strength,
            rng=self.rng,
        )
        df["cluster_id"] = cluster_ids
        df["source"] = "switchback"
        df["unit_id"] = [f"sb_{i}" for i in range(n_units)]
        return df

    def generate_observational_data(self, n_units: int = 6000) -> pd.DataFrame:
        """Historical observational data with strategic confounding & unmeasured shocks."""
        df_cov = _generate_covariates(n_units, self.rng)
        unmeasured_shock = self.rng.normal(0.0, 1.0, size=n_units)

        u = df_cov["undersupply_severity"].to_numpy()
        d = df_cov["dasher_density"].to_numpy()
        w = df_cov["weather_severity"].to_numpy()
        t = df_cov["traffic_index"].to_numpy()

        # Legacy system assigns higher peak pay during undersupply + unmeasured demand shock
        pp_score = np.round(1.0 + 3.0 * u + 1.2 * w + 0.8 * unmeasured_shock + self.rng.normal(0, 0.5, n_units))
        pp_idx = np.clip(pp_score.astype(int), 0, len(self.peak_pay_levels) - 1)
        peak_pay = np.array(self.peak_pay_levels)[pp_idx]

        # Legacy assignment system raises batch rate during favorable supply conditions
        br_score = np.round(2.0 + 0.12 * d - 1.2 * t - 0.7 * unmeasured_shock + self.rng.normal(0, 0.5, n_units))
        br_idx = np.clip(br_score.astype(int), 0, len(self.batch_rate_levels) - 1)
        batch_rate = np.array(self.batch_rate_levels)[br_idx]

        df = compute_true_outcomes(
            df_cov,
            peak_pay,
            batch_rate,
            unmeasured_confounder=unmeasured_shock,
            rng=self.rng,
        )
        df["source"] = "observational"
        df["unit_id"] = [f"obs_{i}" for i in range(n_units)]
        return df
