# Causal ML for Joint Logistics Optimization (DoorDash-Style)

A production-grade causal machine learning and constrained optimization pipeline that replaces independent, target-based logistics heuristics with unified **R-Learner (LightGBM + Softplus)** CATE estimation and a **Constrained Mixed-Integer Linear Program (MILP)** for joint **Peak Pay** and **Batch Rate** optimization.

## Architecture Overview

```
├── configs/default.yaml              # Pipeline, DGP, model, Optuna, and MILP configuration
├── src/
│   ├── data/simulator.py             # Low-exposure A/B, Switchback, & confounded Observational DGP
│   ├── models/
│   │   ├── r_learner.py              # Cross-fitted R-Learner + custom LightGBM Softplus objective
│   │   └── tuning.py                 # Optuna TPE hyperparameter tuning minimizing OOF R-loss
│   ├── optimization/joint_optimizer.py  # HiGHS MILP joint optimizer + legacy heuristic baseline
│   ├── evaluation/
│   │   ├── metrics.py                # Qini, AUUC (scikit-uplift), CATE decile calibration
│   │   ├── hypothesis_tests.py       # Permutation placebo test & bootstrap 95% CIs
│   │   └── robustness.py             # DoWhy refutation suite, negative control, subgroup checks
│   └── explainability/xai.py         # SHAP beeswarm, waterfall, Qini/Uplift, & 2D response surfaces
├── scripts/run_pipeline.py           # End-to-end CLI runner
├── app/dashboard.py                  # Interactive Streamlit stakeholder dashboard
└── tests/                            # Unit & integration tests (pytest)
```

## Quickstart

### 1. Run the Test Suite
```bash
.venv/bin/pytest
```

### 2. Run the End-to-End Pipeline
Fast mode (skips Optuna 100-trial search, uses 200 bootstrap / 20 permutation iterations):
```bash
.venv/bin/python scripts/run_pipeline.py --fast
```
Full production mode (Optuna TPE tuning, 1,000 bootstrap CIs, 100 permutations):
```bash
.venv/bin/python scripts/run_pipeline.py --config configs/default.yaml
```

### 3. Launch the Interactive Stakeholder Dashboard
```bash
.venv/bin/streamlit run app/dashboard.py
```

## Key Methodological Pillars
1. **Experimental Identification**: Trained on low-exposure A/B tests and multi-arm switchback experiments; benchmarked against observational-only models to quantify confounding bias.
2. **R-Learner with Softplus Constraint**: Cross-fitted LightGBM nuisance models $m(x)$ and $e(x)$ with a custom Gauss-Newton LightGBM objective enforcing $\tau(x) = \text{softplus}(f(x)) \ge 0$.
3. **Causal Validation & Refutation**: Holdout RCT Qini/AUUC with bootstrap 95% CIs, permutation placebo tests, negative control outcome checks, and DoWhy (`placebo_treatment_refuter`, `random_common_cause`).
4. **Joint Constrained MILP**: Optimizes `(peak_pay, batch_rate)` simultaneously across geo/time units to minimize total marketplace cost subject to delivery-duration SLA and incentive budget constraints.
