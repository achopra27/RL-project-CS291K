"""Compact tanh-Gaussian actor and value function for BC and PPO."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Normal

from .interface import (
    ACTION_DIM,
    ACTION_NAMES,
    INTERFACE_VERSION,
    OBSERVATION_DIM,
    OBSERVATION_FEATURES,
)


@dataclass(frozen=True)
class PolicyConfig:
    observation_dim: int = OBSERVATION_DIM
    action_dim: int = ACTION_DIM
    hidden_sizes: tuple = (128, 128)


def _mlp(input_dim, hidden_sizes, output_dim):
    layers = []
    width = input_dim
    for hidden in hidden_sizes:
        layers.extend((nn.Linear(width, hidden), nn.Tanh()))
        width = hidden
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Squashed-Gaussian actor with a separate scalar value network."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or PolicyConfig()
        self.actor = _mlp(self.config.observation_dim, self.config.hidden_sizes, self.config.action_dim)
        self.critic = _mlp(self.config.observation_dim, self.config.hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.full((self.config.action_dim,), -0.5))

    def _distribution(self, observations):
        mean = self.actor(observations)
        std = torch.exp(torch.clamp(self.log_std, -5.0, 1.0)).expand_as(mean)
        return Normal(mean, std), mean

    def value(self, observations):
        return self.critic(observations).squeeze(-1)

    def act(self, observation, deterministic=False):
        """Return a normalized action, its log probability, and its value estimate."""
        obs = torch.as_tensor(observation, dtype=torch.float32,
                              device=self.log_std.device)
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        with torch.no_grad():
            dist, mean = self._distribution(obs)
            latent = mean if deterministic else dist.sample()
            action = torch.tanh(latent)
            log_prob = self._squashed_log_prob(dist, latent, action)
            value = self.value(obs)
        return action[0].cpu().numpy(), float(log_prob[0].cpu()), float(value[0].cpu())

    def evaluate_actions(self, observations, actions):
        """Return action log-probabilities, entropy approximation, and value estimates."""
        dist, _ = self._distribution(observations)
        clipped = torch.clamp(actions, -0.999999, 0.999999)
        latent = torch.atanh(clipped)
        log_prob = self._squashed_log_prob(dist, latent, clipped)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, self.value(observations)

    @staticmethod
    def _squashed_log_prob(dist, latent, action):
        correction = torch.log(1.0 - action.pow(2) + 1e-6)
        return (dist.log_prob(latent) - correction).sum(dim=-1)

    def deterministic_action(self, observation):
        return self.act(observation, deterministic=True)[0]


def save_policy(policy, path, metadata=None):
    """Save model weights and the policy's observation/action dimensions."""
    torch.save({
        "state_dict": policy.state_dict(),
        "config": {
            "observation_dim": policy.config.observation_dim,
            "action_dim": policy.config.action_dim,
            "hidden_sizes": list(policy.config.hidden_sizes),
        },
        "interface": {
            "version": INTERFACE_VERSION,
            "observation_features": list(OBSERVATION_FEATURES),
            "action_names": list(ACTION_NAMES),
        },
        "metadata": metadata or {},
    }, path)


def load_policy(path, device="cpu"):
    """Load a policy checkpoint written by :func:`save_policy`."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    interface = checkpoint.get("interface")
    expected_interface = {
        "version": INTERFACE_VERSION,
        "observation_features": list(OBSERVATION_FEATURES),
        "action_names": list(ACTION_NAMES),
    }
    if interface is not None and interface != expected_interface:
        raise ValueError("checkpoint observation/action interface does not match this code version")
    config = PolicyConfig(
        observation_dim=int(checkpoint["config"]["observation_dim"]),
        action_dim=int(checkpoint["config"]["action_dim"]),
        hidden_sizes=tuple(checkpoint["config"]["hidden_sizes"]),
    )
    policy = ActorCritic(config).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy, checkpoint.get("metadata", {})


def behavior_cloning_loss(policy, observations, expert_actions):
    """Squared action error on normalized DAgger labels."""
    prediction = torch.tanh(policy.actor(observations))
    return torch.mean(torch.sum((prediction - expert_actions) ** 2, dim=-1))
