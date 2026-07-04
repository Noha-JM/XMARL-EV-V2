"""
Trainer for XMARL-EV V2.

Purpose:
    Orchestrates the entire PPO training loop:
    1. Environment rollout collection
    2. PPO updates
    3. Periodic evaluation
    4. Checkpointing (agent weights + reward normalizer statistics)
    5. Metric logging (file, console, optional W&B)
    6. Early stopping

    The Trainer is the outermost loop of the system.  It owns NO neural
    network weights, NO environment state, and NO optimiser state.  It
    delegates all of these to PPOAgent and ChargingStationEnvironment.

Architecture:
    Trainer
    ├── ChargingStationEnvironment (training env)
    ├── ChargingStationEnvironment (evaluation env, separate instance)
    ├── PPOAgent (one per station in independent-learner MARL,
    │             or one shared agent in parameter-sharing)
    ├── MetricsAccumulator (training metrics)
    ├── MetricsAccumulator (eval metrics)
    ├── Checkpointer (saves agent.pt + reward_normalizer.json)
    ├── WandbLogger (optional, no-op if wandb not installed or disabled)
    └── SeedManager

Training Loop (high level):
    for each rollout:
        for rollout_steps:
            actions = agent.select_action(obs)
            obs, rewards, dones = env.step(actions)
            agent.store_transition(...)
        ppo_metrics = agent.update()
        if eval_due:
            eval_metrics = evaluate()
        if save_due:
            checkpointer.save(agent, reward_manager, metadata)
        if early_stop_triggered:
            break

Design Decisions:
    - Independent-learner MARL: each station gets its own PPOAgent.
      Parameter-sharing variant uses a single agent for all stations.
      The Trainer supports both via the ``parameter_sharing`` flag.
    - Evaluation uses a separate environment instance with different seeds
      to prevent data leakage between train and eval.
    - The Trainer never imports wandb directly — it calls WandbLogger.
      This keeps wandb strictly optional (no ImportError if not installed).
    - RewardManager state (normaliser statistics) is saved alongside model
      weights so that training can resume without normaliser distribution shift.

Usage Example:
    from config.schemas import XMARLConfig
    from training.trainer import Trainer

    config = XMARLConfig()
    trainer = Trainer(config, use_synthetic_data=True)
    trainer.train()
    trainer.save_results()
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from config.schemas import XMARLConfig
from environment.charging_station_env import ChargingStationEnvironment
from agents.ppo_agent import PPOAgent
from training.checkpointer import Checkpointer
from training.wandb_logger import WandbLogger
from utils.metrics import MetricsAccumulator, EpisodeMetrics
from utils.seed_manager import SeedManager

logger = logging.getLogger(__name__)


class Trainer:
    """Main training loop for XMARL-EV V2.

    Purpose:
        Orchestrates the complete PPO training process: rollout collection,
        PPO updates, evaluation, checkpointing, logging, and early stopping.

    Inputs:
        config: ``XMARLConfig`` — master configuration containing env, agent,
            reward, training, and paths sub-configs.
        use_synthetic_data: If True, environments use synthetic profiles
            instead of loading from disk.
        parameter_sharing: If True, all stations share a single PPOAgent.
            If False, each station has its own independent agent.

    Design Rationale:
        - The Trainer is a pure orchestrator.  It delegates all computation
          to PPOAgent and ChargingStationEnvironment.
        - Train and eval environments are separate instances to prevent
          contamination of evaluation results by training-time exploration.
        - Early stopping is based on mean evaluation return over a patience
          window, not training return (which is noisy and misleading).
    """

    def __init__(
        self,
        config: XMARLConfig,
        use_synthetic_data: bool = False,
        parameter_sharing: bool = True,
    ) -> None:
        self._config = config
        self._train_cfg = config.training
        self._use_synthetic = use_synthetic_data
        self._parameter_sharing = parameter_sharing

        # Seed everything
        SeedManager.set_all(self._train_cfg.seed)

        # Resolve device
        device = self._resolve_device(self._train_cfg.device)
        self._device_str = device

        # Build training environment
        self._train_env = ChargingStationEnvironment(
            config=config.env,
            reward_config=config.reward,
            use_synthetic_data=use_synthetic_data,
        )

        # Build evaluation environment (separate instance, different seed)
        eval_seed = self._train_cfg.seed + 1000
        eval_env_config = config.env
        self._eval_env = ChargingStationEnvironment(
            config=eval_env_config,
            reward_config=config.reward,
            use_synthetic_data=use_synthetic_data,
        )

        # Build agent(s)
        obs_dim = self._train_env.obs_dim
        action_dim = 1  # continuous per-station action
        n_stations = self._train_env.n_stations

        if parameter_sharing:
            # One shared agent for all stations
            self._agents: list[PPOAgent] = [
                PPOAgent(obs_dim, action_dim, config.agent, device=device)
            ]
        else:
            # Independent agent per station
            self._agents = [
                PPOAgent(obs_dim, action_dim, config.agent, device=device)
                for _ in range(n_stations)
            ]

        # Metrics
        self._train_metrics = MetricsAccumulator(window_size=100)
        self._eval_metrics = MetricsAccumulator(window_size=100)

        # Checkpointer
        ckpt_dir = (
            Path(config.paths.checkpoints_dir)
            / config.training.experiment_name
        )
        self._checkpointer = Checkpointer(base_dir=ckpt_dir, max_to_keep=5)

        # W&B logger (no-op if use_wandb=False or wandb not installed)
        self._wandb = WandbLogger(
            enabled=self._train_cfg.use_wandb,
            project=self._train_cfg.project_name,
            run_name=self._train_cfg.experiment_name,
            config=self._build_wandb_config(),
        )

        # Training state
        self._global_step: int = 0
        self._episode_count: int = 0
        self._best_eval_return: float = float("-inf")
        self._no_improve_count: int = 0
        self._start_time: float = 0.0

        # Resume from checkpoint if configured
        if self._train_cfg.resume_from is not None:
            self._resume_from_checkpoint(self._train_cfg.resume_from)

        logger.info(
            "Trainer initialised: total_steps=%d, stations=%d, "
            "parameter_sharing=%s, device=%s",
            self._train_cfg.total_timesteps,
            n_stations,
            parameter_sharing,
            device,
        )

    # ------------------------------------------------------------------ #
    # Main Training Loop                                                   #
    # ------------------------------------------------------------------ #

    def train(self) -> dict[str, Any]:
        """Run the full training loop.

        The loop is structured as a continuous step loop (not a nested
        rollout-then-update loop).  After every environment step, each
        agent's buffer is checked; when full, a PPO update is triggered
        immediately.  This correctly handles parameter-sharing (where N
        stations feed into a single buffer, filling it N× faster).

        Returns:
            Final training summary dict with metrics.
        """
        total_steps = self._train_cfg.total_timesteps
        eval_freq = self._train_cfg.eval_frequency
        save_freq = self._train_cfg.save_frequency
        log_freq = self._train_cfg.log_frequency

        self._start_time = time.time()
        n_stations = self._train_env.n_stations
        early_stopped = False

        # Initial reset
        obs_dict, _ = self._train_env.reset(seed=self._train_cfg.seed)

        # Per-episode accumulators
        ep_returns = {s: 0.0 for s in range(n_stations)}
        ep_lengths = {s: 0 for s in range(n_stations)}
        ep_soh_sum = {s: 0.0 for s in range(n_stations)}
        ep_peak_violations = 0

        logger.info(
            "Training started: %d total steps, eval_freq=%d",
            total_steps, eval_freq,
        )

        while self._global_step < total_steps:
            if early_stopped:
                break

            # ---- Select actions for all stations --------------------
            actions_dict: dict[int, float] = {}
            agent_outputs: dict[int, tuple] = {}

            for s_id in range(n_stations):
                agent = self._get_agent(s_id)
                obs = obs_dict[s_id]
                action_np, log_prob, value = agent.select_action(obs)
                action_f = float(np.clip(action_np[0], -1.0, 1.0))
                actions_dict[s_id] = action_f
                agent_outputs[s_id] = (obs, action_np, log_prob, value)

            # ---- Environment step -----------------------------------
            next_obs_dict, rewards, dones, truncated, infos = (
                self._train_env.step(actions_dict)
            )

            # ---- Store transitions for each station -----------------
            for s_id in range(n_stations):
                agent = self._get_agent(s_id)
                obs, action_np, log_prob, value = agent_outputs[s_id]
                done = dones[s_id] or truncated.get(s_id, False)

                agent.store_transition(
                    obs, action_np, rewards[s_id], done, log_prob, value
                )

                ep_returns[s_id] += rewards[s_id]
                ep_lengths[s_id] += 1
                ep_soh_sum[s_id] += infos[s_id].get("soh", 1.0)

                # Track peak violations
                if infos[s_id].get("charge_kw", 0) > 0:
                    threshold_per_station = (
                        self._config.env.peak_demand_threshold_kw
                        / n_stations
                    )
                    if infos[s_id]["charge_kw"] > threshold_per_station:
                        ep_peak_violations += 1

            self._global_step += 1
            obs_dict = next_obs_dict

            # ---- PPO update if any buffer is full -------------------
            for agent in self._agents:
                if agent.buffer_ready():
                    bootstrap_obs = obs_dict.get(0)
                    metrics = agent.update(last_obs=bootstrap_obs)
                    logger.debug(
                        "PPO update: step=%d, policy_loss=%.4f, "
                        "value_loss=%.4f, entropy=%.4f",
                        self._global_step,
                        metrics["policy_loss"],
                        metrics["value_loss"],
                        metrics["entropy"],
                    )
                    # Log PPO update metrics to W&B
                    self._wandb.log(
                        {f"train/ppo/{k}": v for k, v in metrics.items()},
                        step=self._global_step,
                    )

            # ---- Check if episode ended -----------------------------
            episode_done = self._train_env._done
            if episode_done:
                self._record_training_episode(
                    ep_returns, ep_lengths, ep_soh_sum,
                    ep_peak_violations, infos,
                )
                # Reset accumulators
                ep_returns = {s: 0.0 for s in range(n_stations)}
                ep_lengths = {s: 0 for s in range(n_stations)}
                ep_soh_sum = {s: 0.0 for s in range(n_stations)}
                ep_peak_violations = 0

                obs_dict, _ = self._train_env.reset()

            # ---- Periodic logging -----------------------------------
            if self._global_step % log_freq == 0:
                self._log_progress()

            # ---- Periodic evaluation --------------------------------
            if self._global_step % eval_freq == 0:
                eval_return = self._evaluate()
                if self._check_early_stopping(eval_return):
                    logger.info(
                        "Early stopping triggered at step %d.",
                        self._global_step,
                    )
                    early_stopped = True

            # ---- Periodic save --------------------------------------
            if self._global_step % save_freq == 0:
                self._save_checkpoint()

        # Final save and summary
        self._save_checkpoint(force=True)
        elapsed = time.time() - self._start_time
        summary = self._build_summary(elapsed)

        logger.info(
            "Training complete: %d steps in %.1f seconds (%.0f steps/sec)",
            self._global_step, elapsed,
            self._global_step / max(elapsed, 1e-8),
        )

        # Log final summary to W&B and finish the run
        self._wandb.log(
            {
                "final/total_steps": self._global_step,
                "final/total_episodes": self._episode_count,
                "final/best_eval_return": self._best_eval_return,
                "final/steps_per_second": self._global_step / max(elapsed, 1e-8),
            },
            step=self._global_step,
        )
        self._wandb.finish()

        return summary

    # ------------------------------------------------------------------ #
    # Evaluation                                                           #
    # ------------------------------------------------------------------ #

    def _evaluate(self) -> float:
        """Run evaluation episodes and return mean return.

        Returns:
            Mean total return across evaluation episodes.
        """
        n_eval = self._train_cfg.n_eval_episodes
        n_stations = self._eval_env.n_stations
        eval_returns: list[float] = []

        # Set agents to eval mode
        for agent in self._agents:
            agent.set_training_mode(False)

        for ep in range(n_eval):
            obs_dict, _ = self._eval_env.reset(
                seed=self._train_cfg.seed + 10000 + ep
            )
            ep_return = 0.0
            T = self._eval_env._T

            for t in range(T):
                actions_dict: dict[int, float] = {}
                for s_id in range(n_stations):
                    agent = self._get_agent(s_id)
                    obs = obs_dict[s_id]
                    action_np, _, _ = agent.select_action(
                        obs, deterministic=True
                    )
                    actions_dict[s_id] = float(
                        np.clip(action_np[0], -1.0, 1.0)
                    )

                obs_dict, rewards, dones, _, infos = self._eval_env.step(
                    actions_dict
                )
                for r in rewards.values():
                    ep_return += r

                if self._eval_env._done:
                    break

            eval_returns.append(ep_return)

        # Restore training mode
        for agent in self._agents:
            agent.set_training_mode(True)

        mean_return = float(np.mean(eval_returns))
        std_return = float(np.std(eval_returns))

        logger.info(
            "Evaluation at step %d: mean_return=%.3f (±%.3f) over %d episodes",
            self._global_step, mean_return, std_return, n_eval,
        )

        # Log evaluation metrics to W&B
        self._wandb.log(
            {
                "eval/mean_return": mean_return,
                "eval/std_return": std_return,
                "eval/best_return": self._best_eval_return,
            },
            step=self._global_step,
        )

        return mean_return

    # ------------------------------------------------------------------ #
    # Episode Recording                                                    #
    # ------------------------------------------------------------------ #

    def _record_training_episode(
        self,
        ep_returns: dict[int, float],
        ep_lengths: dict[int, int],
        ep_soh_sum: dict[int, float],
        peak_violations: int,
        last_infos: dict[int, dict],
    ) -> None:
        """Record a completed training episode in MetricsAccumulator."""
        total_return = sum(ep_returns.values())
        total_length = max(ep_lengths.values()) if ep_lengths else 0
        n_stations = len(ep_returns)

        # Compute mean SOH
        mean_soh = 0.0
        soh_loss = 0.0
        if total_length > 0 and n_stations > 0:
            mean_soh = sum(
                ep_soh_sum[s] / max(ep_lengths[s], 1)
                for s in range(n_stations)
            ) / n_stations
            # SOH loss from the last info
            soh_values = [
                last_infos.get(s, {}).get("soh", 1.0) for s in range(n_stations)
            ]
            soh_loss = n_stations - sum(soh_values)

        # EV satisfaction: stations that reached target SOC
        satisfied = sum(
            1
            for s in range(n_stations)
            if last_infos.get(s, {}).get("soc", 0) >= 0.8
        )
        satisfaction_rate = satisfied / max(n_stations, 1)

        ep_metrics = EpisodeMetrics(
            episode_id=self._episode_count,
            total_return=total_return,
            episode_length=total_length,
            reward_components={},  # filled by diagnostics if needed
            mean_soh=mean_soh,
            soh_loss=soh_loss,
            ev_satisfaction_rate=satisfaction_rate,
            pv_utilisation_rate=0.0,
            peak_violations=peak_violations,
        )
        self._train_metrics.record_episode(ep_metrics)
        self._episode_count += 1

    # ------------------------------------------------------------------ #
    # Checkpointing                                                        #
    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, force: bool = False) -> None:
        """Save model checkpoint, reward normalizer state, and metadata."""
        summary = self._train_metrics.get_summary()
        mean_return = summary.get("mean_return", float("-inf"))
        is_best = mean_return > self._best_eval_return

        if is_best:
            self._best_eval_return = mean_return

        metadata = {
            "step": self._global_step,
            "episode_count": self._episode_count,
            "mean_return": mean_return,
            "best_return": self._best_eval_return,
            "elapsed_seconds": time.time() - self._start_time,
        }

        # Save the first agent (in parameter-sharing, there's only one).
        # Also save the reward manager from the training environment so that
        # normaliser statistics are fully restored on resume.
        self._checkpointer.save(
            agent=self._agents[0],
            reward_manager=self._train_env.reward_manager,
            metadata=metadata,
            is_best=is_best,
        )

    def _resume_from_checkpoint(self, path: str) -> None:
        """Resume training from a checkpoint directory.

        Restores both the PPOAgent neural network weights AND the
        RewardManager normaliser statistics so that training continues
        with the correct reward scaling.

        Args:
            path: Path to the checkpoint directory.
        """
        try:
            ckpt = Checkpointer(base_dir=path)
            agent, metadata = ckpt.load_latest(
                self._agents[0],
                reward_manager=self._train_env.reward_manager,
            )
            self._global_step = metadata.get("step", 0)
            self._episode_count = metadata.get("episode_count", 0)
            self._best_eval_return = metadata.get(
                "best_return", float("-inf")
            )
            logger.info(
                "Resumed from checkpoint: step=%d, episodes=%d",
                self._global_step, self._episode_count,
            )
        except FileNotFoundError:
            logger.warning(
                "Checkpoint not found at '%s'. Starting fresh.", path
            )

    # ------------------------------------------------------------------ #
    # Early Stopping                                                       #
    # ------------------------------------------------------------------ #

    def _check_early_stopping(self, eval_return: float) -> bool:
        """Check if early stopping criteria are met.

        Args:
            eval_return: Mean evaluation return from the latest evaluation.

        Returns:
            True if training should stop.
        """
        patience = self._train_cfg.early_stopping_patience
        if patience is None:
            return False

        if eval_return > self._best_eval_return:
            self._best_eval_return = eval_return
            self._no_improve_count = 0
        else:
            self._no_improve_count += 1

        if self._no_improve_count >= patience:
            return True
        return False

    # ------------------------------------------------------------------ #
    # Logging                                                              #
    # ------------------------------------------------------------------ #

    def _log_progress(self) -> None:
        """Log current training progress to logger and W&B."""
        elapsed = time.time() - self._start_time
        steps_per_sec = self._global_step / max(elapsed, 1e-8)
        remaining = (
            (self._train_cfg.total_timesteps - self._global_step) / max(steps_per_sec, 1e-8)
        )

        summary = self._train_metrics.get_summary()
        mean_return = summary.get("mean_return", 0.0)

        logger.info(
            "Step %d/%d (%.0f%%) | episodes=%d | "
            "mean_return=%.3f | %.0f steps/s | ETA %.0fs",
            self._global_step,
            self._train_cfg.total_timesteps,
            100.0 * self._global_step / self._train_cfg.total_timesteps,
            self._episode_count,
            mean_return,
            steps_per_sec,
            remaining,
        )

        # Log to W&B
        self._wandb.log(
            {
                "train/mean_return": mean_return,
                "train/episodes": self._episode_count,
                "train/steps_per_sec": steps_per_sec,
                "train/mean_soh": summary.get("mean_soh", 0.0),
                "train/mean_ev_satisfaction": summary.get("mean_ev_satisfaction", 0.0),
                "train/mean_pv_utilisation": summary.get("mean_pv_utilisation", 0.0),
                "train/mean_peak_violations": summary.get("mean_peak_violations", 0.0),
            },
            step=self._global_step,
        )

    # ------------------------------------------------------------------ #
    # Agent Selection                                                      #
    # ------------------------------------------------------------------ #

    def _get_agent(self, station_id: int) -> PPOAgent:
        """Return the agent responsible for a given station.

        Args:
            station_id: Station index.

        Returns:
            PPOAgent — shared agent (index 0) if parameter_sharing,
            else per-station agent.
        """
        if self._parameter_sharing:
            return self._agents[0]
        return self._agents[station_id]

    # ------------------------------------------------------------------ #
    # Results                                                              #
    # ------------------------------------------------------------------ #

    def _build_summary(self, elapsed: float) -> dict[str, Any]:
        """Build a final training summary dict.

        Args:
            elapsed: Total training wall-clock time in seconds.

        Returns:
            Dict with all summary metrics.
        """
        train_summary = self._train_metrics.get_summary()
        return {
            "total_steps": self._global_step,
            "total_episodes": self._episode_count,
            "elapsed_seconds": elapsed,
            "steps_per_second": self._global_step / max(elapsed, 1e-8),
            "best_eval_return": self._best_eval_return,
            "training_metrics": train_summary,
        }

    def save_results(self, path: str | None = None) -> None:
        """Save training metrics to CSV.

        Args:
            path: Output CSV path.  If None, uses config paths.
        """
        if path is None:
            results_dir = Path(self._config.paths.results_dir)
            results_dir.mkdir(parents=True, exist_ok=True)
            path = str(
                results_dir
                / f"{self._config.training.experiment_name}_metrics.csv"
            )
        self._train_metrics.save_csv(path)

    def save_diagnostics(self, path: str | None = None) -> None:
        """Export per-episode reward diagnostics to CSV.

        This exports the DiagnosticsLogger data — per-component raw,
        normalised, weighted values and contribution fractions — which are
        the key artefacts for investigating reward balance in the paper.

        Args:
            path: Output CSV path.  If None, uses config paths.
        """
        if path is None:
            diag_dir = Path(self._config.paths.diagnostics_dir)
            diag_dir.mkdir(parents=True, exist_ok=True)
            path = str(
                diag_dir
                / f"{self._config.training.experiment_name}_diagnostics.csv"
            )
        else:
            # Ensure the parent directory exists even when path is explicit
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        try:
            df = self._train_env.diagnostics.to_dataframe()
            df.to_csv(path, index=False)
            logger.info("Diagnostics saved to %s (%d rows)", path, len(df))
        except ImportError:
            logger.warning(
                "pandas not installed; diagnostics CSV not saved.  "
                "Install pandas: pip install pandas"
            )

    def _build_wandb_config(self) -> dict[str, Any]:
        """Build a flat dict of hyperparameters for W&B config tracking.

        Returns:
            Dict with key training/agent/reward hyperparameters.
        """
        cfg = self._config
        return {
            # Training
            "total_timesteps": cfg.training.total_timesteps,
            "seed": cfg.training.seed,
            "device": cfg.training.device,
            "parameter_sharing": self._parameter_sharing,
            # PPO
            "lr": cfg.agent.ppo.learning_rate,
            "gamma": cfg.agent.ppo.gamma,
            "gae_lambda": cfg.agent.ppo.gae_lambda,
            "clip_epsilon": cfg.agent.ppo.clip_epsilon,
            "n_epochs": cfg.agent.ppo.n_epochs,
            "batch_size": cfg.agent.ppo.batch_size,
            "rollout_steps": cfg.agent.ppo.rollout_steps,
            "entropy_coef": cfg.agent.ppo.entropy_coef,
            # Reward weights
            "w_cost": cfg.reward.cost.weight,
            "w_v2g": cfg.reward.v2g.weight,
            "w_renewable": cfg.reward.renewable.weight,
            "w_degradation": cfg.reward.degradation.weight,
            "w_peak": cfg.reward.peak.weight,
            "w_waiting": cfg.reward.waiting.weight,
            "w_completion": cfg.reward.completion.weight,
            # Environment
            "n_stations": cfg.env.charging_station.num_stations,
            "episode_length_hours": cfg.env.charging_station.episode_length_hours,
        }

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def global_step(self) -> int:
        """Current global training step."""
        return self._global_step

    @property
    def episode_count(self) -> int:
        """Total training episodes completed."""
        return self._episode_count

    @property
    def train_metrics(self) -> MetricsAccumulator:
        """Training metrics accumulator."""
        return self._train_metrics

    @property
    def agents(self) -> list[PPOAgent]:
        """List of PPOAgent instances."""
        return self._agents

    @property
    def train_env(self) -> ChargingStationEnvironment:
        """The training environment instance (for diagnostics access)."""
        return self._train_env

    @property
    def eval_env(self) -> ChargingStationEnvironment:
        """The evaluation environment instance."""
        return self._eval_env

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_device(device_str: str) -> str:
        """Resolve 'auto' device to an actual device string."""
        if device_str == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
            return "cpu"
        return device_str

    def __repr__(self) -> str:
        return (
            f"Trainer("
            f"steps={self._global_step}/{self._train_cfg.total_timesteps}, "
            f"episodes={self._episode_count}, "
            f"agents={len(self._agents)}, "
            f"sharing={self._parameter_sharing})"
        )
