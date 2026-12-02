"""Configuration dataclasses and YAML loader for the Causal ML Logistics pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml


@dataclass
class DataConfig:
    n_ab_units: int = 8000
    n_switchback_units: int = 6000
    n_obs_units: int = 6000
    n_holdout_rct_units: int = 4000
    peak_pay_levels: List[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0, 4.0])
    batch_rate_levels: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5])
    switchback_clusters: int = 200
    carryover_strength: float = 0.15


@dataclass
class ModelConfig:
    n_folds: int = 5
    softplus_beta: float = 1.0
    enforce_non_negative: bool = True
    num_leaves: int = 31
    learning_rate: float = 0.05
    feature_fraction: float = 0.8
    min_data_in_leaf: int = 80
    n_estimators: int = 200


@dataclass
class TuningConfig:
    enabled: bool = True
    n_trials: int = 100
    timeout_seconds: Optional[int] = 180


@dataclass
class EvaluationConfig:
    n_bootstrap: int = 1000
    n_permutations: int = 100
    alpha: float = 0.05


@dataclass
class OptimizationConfig:
    max_avg_delivery_duration_delta: float = 2.0
    total_incentive_budget_per_unit: float = 2.5
    sla_duration_cap_minutes: float = 34.0


@dataclass
class PipelineConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)


def load_config(path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    data_cfg = DataConfig(**raw.get("data", {}))
    model_raw = dict(raw.get("model", {}))
    lgb_defaults = model_raw.pop("default_lgb_params", {})
    lgb_defaults.pop("verbose", None)
    model_cfg = ModelConfig(**model_raw, **lgb_defaults)
    tuning_cfg = TuningConfig(**raw.get("tuning", {}))
    eval_cfg = EvaluationConfig(**raw.get("evaluation", {}))
    opt_cfg = OptimizationConfig(**raw.get("optimization", {}))

    return PipelineConfig(
        seed=raw.get("seed", 42),
        data=data_cfg,
        model=model_cfg,
        tuning=tuning_cfg,
        evaluation=eval_cfg,
        optimization=opt_cfg,
    )
