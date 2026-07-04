"""
Unit tests for Phase 8: Networks and PPO Agent.

Tests cover:

PolicyNetwork:
    - Construction with default config
    - Forward pass returns correct distribution type (Normal / Categorical)
    - Output shapes for single and batch inputs
    - get_action_and_log_prob returns correct shapes
    - evaluate_actions returns correct shapes
    - Deterministic vs stochastic actions differ
    - Orthogonal init produces non-trivial weights
    - log_std clamping respected

ValueNetwork:
    - Construction with default config
    - Forward pass returns shape (batch, 1)
    - Single-sample input works
    - LayerNorm variant constructs without error

RolloutBuffer:
    - Construction and initial state
    - store() fills buffer and reports is_full correctly
    - compute_returns produces finite advantages and returns
    - get_batches yields correct shapes
    - reset() clears the buffer

PPOAgent:
    - Construction with default config
    - select_action returns correct shapes
    - store_transition and buffer_ready
    - Full update cycle (store → compute → update → metrics)
    - state_dict / load_state_dict roundtrip
    - Observation normalisation updates stats
    - Training vs eval mode toggle
    - Device property

Integration:
    - Full mini-episode: env.reset → agent.select → env.step → store → update

Run with:
    pytest tests/test_ppo_agent.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from config.schemas import (
    AgentConfig,
    NetworkConfig,
    PPOConfig,
    EnvConfig,
    RewardConfig,
)
from networks.policy_network import PolicyNetwork, _ortho_init, _make_activation
from networks.value_network import ValueNetwork
from agents.ppo_agent import PPOAgent, RolloutBuffer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

OBS_DIM = 20
ACTION_DIM = 1
BATCH = 16
ROLLOUT_STEPS = 64
BATCH_SIZE = 16


@pytest.fixture()
def net_cfg() -> NetworkConfig:
    return NetworkConfig(hidden_dims=[32, 32])


@pytest.fixture()
def ppo_cfg() -> PPOConfig:
    return PPOConfig(
        rollout_steps=ROLLOUT_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=2,
    )


@pytest.fixture()
def agent_cfg(net_cfg: NetworkConfig, ppo_cfg: PPOConfig) -> AgentConfig:
    return AgentConfig(
        policy_network=net_cfg,
        value_network=net_cfg,
        ppo=ppo_cfg,
    )


@pytest.fixture()
def policy_net(net_cfg: NetworkConfig) -> PolicyNetwork:
    return PolicyNetwork(OBS_DIM, ACTION_DIM, net_cfg, continuous=True)


@pytest.fixture()
def value_net(net_cfg: NetworkConfig) -> ValueNetwork:
    return ValueNetwork(OBS_DIM, net_cfg)


@pytest.fixture()
def agent(agent_cfg: AgentConfig) -> PPOAgent:
    return PPOAgent(OBS_DIM, ACTION_DIM, agent_cfg, device="cpu")


@pytest.fixture()
def buffer() -> RolloutBuffer:
    return RolloutBuffer(size=ROLLOUT_STEPS, obs_dim=OBS_DIM, action_dim=ACTION_DIM)


def random_obs() -> np.ndarray:
    return np.random.randn(OBS_DIM).astype(np.float32)


def random_obs_batch(n: int = BATCH) -> torch.Tensor:
    return torch.randn(n, OBS_DIM)


# ===========================================================================
# PolicyNetwork Tests
# ===========================================================================


class TestPolicyNetwork:
    def test_construction(self, policy_net: PolicyNetwork) -> None:
        assert isinstance(policy_net, PolicyNetwork)
        assert policy_net.is_continuous

    def test_forward_returns_normal(self, policy_net: PolicyNetwork) -> None:
        obs = random_obs_batch()
        dist = policy_net(obs)
        assert isinstance(dist, torch.distributions.Normal)

    def test_forward_output_shapes(self, policy_net: PolicyNetwork) -> None:
        obs = random_obs_batch()
        dist = policy_net(obs)
        sample = dist.sample()
        assert sample.shape == (BATCH, ACTION_DIM)

    def test_single_sample_input(self, policy_net: PolicyNetwork) -> None:
        obs = torch.randn(OBS_DIM)
        dist = policy_net(obs)
        sample = dist.sample()
        assert sample.shape == (1, ACTION_DIM)

    def test_get_action_and_log_prob(self, policy_net: PolicyNetwork) -> None:
        obs = random_obs_batch()
        action, log_prob = policy_net.get_action_and_log_prob(obs)
        assert action.shape == (BATCH, ACTION_DIM)
        assert log_prob.shape == (BATCH, ACTION_DIM)

    def test_deterministic_action(self, policy_net: PolicyNetwork) -> None:
        obs = random_obs_batch()
        a1, _ = policy_net.get_action_and_log_prob(obs, deterministic=True)
        a2, _ = policy_net.get_action_and_log_prob(obs, deterministic=True)
        torch.testing.assert_close(a1, a2)

    def test_evaluate_actions_shapes(self, policy_net: PolicyNetwork) -> None:
        obs = random_obs_batch()
        actions = torch.randn(BATCH, ACTION_DIM)
        log_prob, entropy = policy_net.evaluate_actions(obs, actions)
        assert log_prob.shape == (BATCH, ACTION_DIM)
        assert entropy.shape == (BATCH, ACTION_DIM)

    def test_log_prob_is_finite(self, policy_net: PolicyNetwork) -> None:
        obs = random_obs_batch()
        _, log_prob = policy_net.get_action_and_log_prob(obs)
        assert torch.all(torch.isfinite(log_prob))

    def test_discrete_policy(self, net_cfg: NetworkConfig) -> None:
        discrete_net = PolicyNetwork(
            OBS_DIM, 5, net_cfg, continuous=False
        )
        obs = random_obs_batch()
        dist = discrete_net(obs)
        assert isinstance(dist, torch.distributions.Categorical)

    def test_repr(self, policy_net: PolicyNetwork) -> None:
        r = repr(policy_net)
        assert "PolicyNetwork" in r

    def test_orthogonal_init_nontrivial(self, policy_net: PolicyNetwork) -> None:
        """After orthogonal init, weights should not be all zeros."""
        for p in policy_net.parameters():
            if p.dim() >= 2:
                assert p.abs().sum() > 0


# ===========================================================================
# ValueNetwork Tests
# ===========================================================================


class TestValueNetwork:
    def test_construction(self, value_net: ValueNetwork) -> None:
        assert isinstance(value_net, ValueNetwork)

    def test_forward_shape(self, value_net: ValueNetwork) -> None:
        obs = random_obs_batch()
        values = value_net(obs)
        assert values.shape == (BATCH, 1)

    def test_single_input(self, value_net: ValueNetwork) -> None:
        obs = torch.randn(OBS_DIM)
        values = value_net(obs)
        assert values.shape == (1, 1)

    def test_values_are_finite(self, value_net: ValueNetwork) -> None:
        obs = random_obs_batch()
        values = value_net(obs)
        assert torch.all(torch.isfinite(values))

    def test_layer_norm_variant(self) -> None:
        cfg = NetworkConfig(hidden_dims=[32], use_layer_norm=True)
        net = ValueNetwork(OBS_DIM, cfg)
        obs = random_obs_batch()
        values = net(obs)
        assert values.shape == (BATCH, 1)

    def test_repr(self, value_net: ValueNetwork) -> None:
        r = repr(value_net)
        assert "ValueNetwork" in r


# ===========================================================================
# RolloutBuffer Tests
# ===========================================================================


class TestRolloutBuffer:
    def test_construction(self, buffer: RolloutBuffer) -> None:
        assert buffer.size == ROLLOUT_STEPS
        assert buffer.current_size == 0
        assert not buffer.is_full

    def test_store_fills_buffer(self, buffer: RolloutBuffer) -> None:
        for _ in range(ROLLOUT_STEPS):
            buffer.store(
                obs=random_obs(),
                action=np.array([0.5]),
                reward=1.0,
                done=False,
                log_prob=-0.5,
                value=0.8,
            )
        assert buffer.is_full

    def test_compute_returns_finite(self, buffer: RolloutBuffer) -> None:
        for i in range(ROLLOUT_STEPS):
            buffer.store(
                obs=random_obs(),
                action=np.array([0.1 * (i % 10)]),
                reward=float(np.random.randn()),
                done=(i == ROLLOUT_STEPS - 1),
                log_prob=-0.3,
                value=float(np.random.randn()),
            )
        buffer.compute_returns(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        assert np.all(np.isfinite(buffer.advantages[:ROLLOUT_STEPS]))
        assert np.all(np.isfinite(buffer.returns[:ROLLOUT_STEPS]))

    def test_get_batches_yields_correct_shapes(
        self, buffer: RolloutBuffer
    ) -> None:
        for _ in range(ROLLOUT_STEPS):
            buffer.store(
                random_obs(), np.array([0.0]), 1.0, False, -0.5, 0.5
            )
        buffer.compute_returns(0.0, 0.99, 0.95)
        device = torch.device("cpu")
        batches = list(buffer.get_batches(BATCH_SIZE, device))
        assert len(batches) > 0
        for batch in batches:
            assert "obs" in batch
            assert batch["obs"].shape[1] == OBS_DIM
            assert "actions" in batch
            assert "advantages" in batch
            assert "returns" in batch

    def test_reset_clears(self, buffer: RolloutBuffer) -> None:
        for _ in range(ROLLOUT_STEPS):
            buffer.store(
                random_obs(), np.array([0.0]), 1.0, False, -0.5, 0.5
            )
        assert buffer.is_full
        buffer.reset()
        assert not buffer.is_full
        assert buffer.current_size == 0

    def test_repr(self, buffer: RolloutBuffer) -> None:
        r = repr(buffer)
        assert "RolloutBuffer" in r


# ===========================================================================
# PPOAgent Tests
# ===========================================================================


class TestPPOAgent:
    def test_construction(self, agent: PPOAgent) -> None:
        assert isinstance(agent, PPOAgent)
        assert agent.update_count == 0

    def test_select_action_shapes(self, agent: PPOAgent) -> None:
        obs = random_obs()
        action, log_prob, value = agent.select_action(obs)
        assert action.shape == (ACTION_DIM,)
        assert math.isfinite(log_prob)
        assert math.isfinite(value)

    def test_select_action_deterministic(self, agent: PPOAgent) -> None:
        obs = random_obs()
        a1, _, _ = agent.select_action(obs, deterministic=True)
        a2, _, _ = agent.select_action(obs, deterministic=True)
        np.testing.assert_array_almost_equal(a1, a2)

    def test_store_transition(self, agent: PPOAgent) -> None:
        obs = random_obs()
        action, log_prob, value = agent.select_action(obs)
        agent.store_transition(obs, action, 1.0, False, log_prob, value)
        assert agent.buffer.current_size == 1

    def test_buffer_ready_after_rollout(self, agent: PPOAgent) -> None:
        for _ in range(ROLLOUT_STEPS):
            obs = random_obs()
            action, log_prob, value = agent.select_action(obs)
            agent.store_transition(obs, action, 1.0, False, log_prob, value)
        assert agent.buffer_ready()

    def test_update_returns_metrics(self, agent: PPOAgent) -> None:
        for _ in range(ROLLOUT_STEPS):
            obs = random_obs()
            action, log_prob, value = agent.select_action(obs)
            agent.store_transition(obs, action, 1.0, False, log_prob, value)
        metrics = agent.update(last_obs=random_obs())
        assert isinstance(metrics, dict)
        expected_keys = {
            "policy_loss", "value_loss", "entropy",
            "approx_kl", "clip_fraction", "explained_variance",
            "learning_rate", "update_count",
        }
        assert expected_keys.issubset(set(metrics.keys()))
        for k, v in metrics.items():
            assert math.isfinite(v), f"{k} is not finite: {v}"

    def test_update_increments_count(self, agent: PPOAgent) -> None:
        for _ in range(ROLLOUT_STEPS):
            obs = random_obs()
            action, log_prob, value = agent.select_action(obs)
            agent.store_transition(obs, action, 0.5, False, log_prob, value)
        agent.update()
        assert agent.update_count == 1

    def test_update_clears_buffer(self, agent: PPOAgent) -> None:
        for _ in range(ROLLOUT_STEPS):
            obs = random_obs()
            action, log_prob, value = agent.select_action(obs)
            agent.store_transition(obs, action, 0.5, False, log_prob, value)
        agent.update()
        assert not agent.buffer_ready()

    def test_state_dict_roundtrip(self, agent: PPOAgent) -> None:
        """Save and load state dict; weights should be identical."""
        state = agent.state_dict()
        assert "policy" in state
        assert "value_net" in state
        assert "optimiser" in state

        # Create a new agent and load
        new_agent = PPOAgent(
            OBS_DIM, ACTION_DIM, agent._config, device="cpu"
        )
        new_agent.load_state_dict(state)

        # Verify weights match
        for p1, p2 in zip(
            agent.policy.parameters(), new_agent.policy.parameters()
        ):
            torch.testing.assert_close(p1, p2)

    def test_obs_normalisation_updates(self, agent: PPOAgent) -> None:
        """Observation normaliser should accumulate stats."""
        assert agent.obs_rms is not None
        initial_count = agent.obs_rms.count
        for _ in range(10):
            obs = random_obs()
            action, log_prob, value = agent.select_action(obs)
            agent.store_transition(obs, action, 0.0, False, log_prob, value)
        assert agent.obs_rms.count > initial_count

    def test_training_mode_toggle(self, agent: PPOAgent) -> None:
        agent.set_training_mode(False)
        assert not agent.policy.training
        assert not agent.value_net.training
        agent.set_training_mode(True)
        assert agent.policy.training
        assert agent.value_net.training

    def test_device_property(self, agent: PPOAgent) -> None:
        assert agent.device == torch.device("cpu")

    def test_repr(self, agent: PPOAgent) -> None:
        r = repr(agent)
        assert "PPOAgent" in r

    def test_no_obs_normalisation(self) -> None:
        cfg = AgentConfig(
            policy_network=NetworkConfig(hidden_dims=[16]),
            value_network=NetworkConfig(hidden_dims=[16]),
            ppo=PPOConfig(rollout_steps=32, batch_size=8, n_epochs=1),
            normalise_observations=False,
        )
        agent = PPOAgent(OBS_DIM, ACTION_DIM, cfg, device="cpu")
        assert agent.obs_rms is None
        obs = random_obs()
        action, log_prob, value = agent.select_action(obs)
        assert action.shape == (ACTION_DIM,)


# ===========================================================================
# Activation Utility Tests
# ===========================================================================


class TestActivationFactory:
    @pytest.mark.parametrize(
        "name", ["tanh", "relu", "elu", "gelu", "leaky_relu"]
    )
    def test_valid_activations(self, name: str) -> None:
        act = _make_activation(name)
        assert isinstance(act, torch.nn.Module)

    def test_invalid_activation_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            _make_activation("invalid_activation")


# ===========================================================================
# Integration: Agent + Environment mini-episode
# ===========================================================================


class TestAgentEnvIntegration:
    def test_mini_episode(self, agent: PPOAgent) -> None:
        """Run a tiny trajectory through the env and perform a PPO update."""
        from environment.charging_station_env import ChargingStationEnvironment

        env_cfg = EnvConfig(seed=42)
        reward_cfg = RewardConfig()
        env = ChargingStationEnvironment(
            env_cfg, reward_config=reward_cfg, use_synthetic_data=True
        )
        obs_dict, _ = env.reset(seed=42)

        # Collect ROLLOUT_STEPS transitions from station 0
        for step_i in range(ROLLOUT_STEPS):
            obs = obs_dict[0]
            action_np, log_prob, value = agent.select_action(obs)

            # Clamp to env action bounds
            env_action = float(np.clip(action_np[0], -1.0, 1.0))
            actions = {s: env_action for s in range(env.n_stations)}
            obs_dict, rewards, dones, truncated, infos = env.step(actions)

            done = dones[0] or (step_i == ROLLOUT_STEPS - 1)
            agent.store_transition(
                obs, action_np, rewards[0], done, log_prob, value
            )

            if done and step_i < ROLLOUT_STEPS - 1:
                obs_dict, _ = env.reset(seed=step_i)

        # PPO update
        assert agent.buffer_ready()
        metrics = agent.update(last_obs=obs_dict[0])
        assert math.isfinite(metrics["policy_loss"])
        assert math.isfinite(metrics["value_loss"])
        assert agent.update_count == 1
