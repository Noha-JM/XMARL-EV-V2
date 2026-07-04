"""
training package — XMARL-EV V2.

Modules (Phase 9 — Training Pipeline):
    trainer        — Trainer (PPO training loop orchestrator)
    checkpointer   — Checkpointer (save/load agent + reward normalizer state)
    wandb_logger   — WandbLogger (optional W&B integration, no-op if disabled)
"""

from training.trainer import Trainer
from training.checkpointer import Checkpointer
from training.wandb_logger import WandbLogger

__all__ = [
    "Trainer",
    "Checkpointer",
    "WandbLogger",
]
