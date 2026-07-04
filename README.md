# XMARL-EV V2

**Explainable Multi-Agent Reinforcement Learning for Smart EV Charging with Battery Degradation**  
*using the NASA ARC Battery Dataset*

---

## Overview

XMARL-EV V2 is a publication-quality research framework for optimising EV charging stations simultaneously across six objectives:

| Objective | Metric |
|---|---|
| Electricity cost | Tariff-based cost minimisation |
| Renewable utilisation | PV self-consumption ratio |
| V2G revenue | Grid sell-back earnings |
| Battery degradation | SOH capacity fade (monetary) |
| EV satisfaction | SOC target fulfilment rate |
| Peak demand | Peak-to-average ratio reduction |

All decisions are interpretable through integrated SHAP, gradient attribution, and counterfactual XAI methods.

---

## Key Innovations (vs. V1)

| V1 Problem | V2 Fix |
|---|---|
| Reward scales dominated learning | Online Welford normalisation before weighting |
| Weight tuning had no effect | Weights apply post-normalisation (express priority) |
| SHAP ignored degradation | 6 dedicated degradation features in observation |
| No reward diagnostics | `DiagnosticsLogger` records every component per episode |
| God-object environment | Split into 6 focused classes (SRP) |

---

## Project Structure

```
XMARL-EV-V2/
├── config/          # YAML configs + typed dataclasses
├── data/            # NASA battery, tariff, PV, EV schedule data
├── environment/     # ChargingStationEnv + 5 sub-modules
├── agents/          # PPOAgent + AbstractAgent
├── networks/        # PolicyNetwork, ValueNetwork
├── memory/          # RolloutBuffer (GAE)
├── training/        # Trainer, Checkpointer
├── evaluation/      # Evaluator
├── explainability/  # SHAP, Gradient, Counterfactual, FeatureImportance
├── experiments/     # Training, eval, ablation, sweep scripts
├── paper/           # LaTeX source
├── results/         # Logs, checkpoints, plots, XAI artefacts
├── utils/           # ConfigLoader, Logging, RunningMeanStd, Seeds, Metrics
├── tests/           # pytest unit tests for every module
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add NASA battery data (see data/nasa/README.md)
# Download from: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

# 3. Run all tests (Phase 2 — no training data needed yet)
pytest tests/ -v

# 4. Train (after Phase 9)
python experiments/train_single_agent.py

# 5. Evaluate + XAI (after Phase 11)
python experiments/eval_single_agent.py --checkpoint results/checkpoints/latest/
```

---

## Configuration

All hyperparameters live in `config/`:

| File | Controls |
|---|---|
| `env_config.yaml` | NASA battery model, BESS, charging station, observation |
| `reward_config.yaml` | Component weights (applied **after** normalisation) |
| `agent_config.yaml` | PPO hyperparameters, network architecture |
| `training_config.yaml` | Timestep budget, eval/checkpoint/log frequencies |
| `paths_config.yaml` | All file system paths |

Override any field without touching code:

```python
from utils import ConfigLoader
loader = ConfigLoader("config")
cfg = loader.load_all(overrides={"training": {"seed": 7}, "reward": {"degradation": {"weight": 3.0}}})
```

---

## Reward Architecture (V2 Core Fix)

```
Raw component  →  Welford normalise (≈ N(0,1))  →  × weight  →  sum
```

Weights express **priority**, not scale compensation. All weights default to 1.0 except:
- `degradation`: 2.0 (primary research focus)
- `completion`: 1.5 (EV user satisfaction)
- `waiting`: 0.5 (soft penalty)

---

## Phased Development

| Phase | Status | Deliverable |
|---|---|---|
| 1 | ✅ | Architecture document |
| 2 | ✅ | Config + Logging + Utils |
| 3 | ⬜ | Data loaders |
| 4 | ⬜ | BatteryDegradationEngine |
| 5 | ⬜ | ObservationBuilder |
| 6 | ⬜ | RewardNormalizer + RewardManager + DiagnosticsLogger |
| 7 | ⬜ | ChargingStationEnvironment |
| 8 | ⬜ | PPO Agent |
| 9 | ⬜ | Training Pipeline |
| 10 | ⬜ | Evaluation Pipeline |
| 11 | ⬜ | Explainability |
| 12 | ⬜ | Experiments |
| 13 | ⬜ | Paper Figures |

---

## Citation

*To be added upon publication.*

---

## License

*To be determined.*
