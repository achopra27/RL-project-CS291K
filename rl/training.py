"""Behavior cloning, DAgger aggregation and PPO fine-tuning."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .interface import ACTION_DIM
from .policy import behavior_cloning_loss


@dataclass
class PPOConfig:
    rollout_steps: int = 1024
    update_epochs: int = 8
    minibatch_size: int = 256
    gamma: float = 0.999
    gae_lambda: float = 0.97
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.005
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5


def build_default_paths(plan_wind=(0.0, 0.0)):
    """Plan a small route pool once; environments only consume the resulting paths."""
    from benders.planning import plan

    route_corners = (
        [(0.0, 0.0, 100.0), (300.0, 0.0, 100.0), (300.0, 300.0, 100.0),
         (600.0, 300.0, 100.0)],
        [(0.0, 0.0, 100.0), (250.0, 0.0, 100.0), (250.0, -250.0, 100.0),
         (500.0, -250.0, 100.0)],
    )
    return [plan(corners, wind=plan_wind) for corners in route_corners]


def sample_episode_options(rng, paths, wind_limit=5.0):
    """Sample a preplanned route and a steady wind surprise for one episode."""
    if not paths:
        raise ValueError("at least one preplanned path is required")
    if not np.isfinite(wind_limit) or wind_limit < 0:
        raise ValueError("wind_limit must be finite and non-negative")
    path = paths[int(rng.integers(len(paths)))]
    wind = np.array([
        rng.uniform(-wind_limit, wind_limit),
        rng.uniform(-wind_limit, wind_limit),
        0.0,
    ], dtype=float)
    seed = int(rng.integers(0, 2**31 - 1))
    return {"path": path, "wind": wind, "sim_seed": seed, "sensor_seed": seed + 1}


def collect_expert_data(env, episodes, paths, rng, wind_limit=5.0):
    """Collect state/action demonstrations by executing the classical controller."""
    observations, actions, episode_returns = [], [], []
    for _ in range(episodes):
        obs, _ = env.reset(options=sample_episode_options(rng, paths, wind_limit))
        total_reward = 0.0
        while True:
            next_obs, reward, terminated, truncated, info = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
            observations.append(obs.copy())
            actions.append(info["expert_action"].copy())
            total_reward += reward
            obs = next_obs
            if terminated or truncated:
                break
        episode_returns.append(total_reward)
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32), episode_returns


def train_behavior_cloning(policy, observations, actions, epochs=10, batch_size=256, learning_rate=3e-4):
    """Fit the policy actor to normalized expert actions."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if len(observations) == 0 or len(observations) != len(actions):
        raise ValueError("behavior-cloning data must contain matching non-empty observations and actions")
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=learning_rate)
    obs_tensor = torch.as_tensor(observations, dtype=torch.float32)
    action_tensor = torch.as_tensor(actions, dtype=torch.float32)
    losses = []
    for _ in range(epochs):
        indices = torch.randperm(len(obs_tensor))
        epoch_losses = []
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            loss = behavior_cloning_loss(policy, obs_tensor[batch], action_tensor[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
    return losses


def train_dagger(
    policy,
    expert_env,
    learner_env,
    paths,
    initial_episodes=5,
    iterations=5,
    episodes_per_iteration=2,
    bc_epochs=10,
    wind_limit=5.0,
    seed=0,
):
    """Warm-start with expert demonstrations, then aggregate learner-state labels."""
    if initial_episodes < 1 or iterations < 0 or episodes_per_iteration < 1 or bc_epochs < 1:
        raise ValueError("episode counts and bc_epochs must be positive; iterations may be zero")
    if not np.isfinite(wind_limit) or wind_limit < 0:
        raise ValueError("wind_limit must be finite and non-negative")
    rng = np.random.default_rng(seed)
    obs_data, action_data, expert_returns = collect_expert_data(
        expert_env, initial_episodes, paths, rng, wind_limit)
    history = {"bc_loss": [], "expert_returns": expert_returns, "dagger_episodes": []}
    history["bc_loss"].extend(train_behavior_cloning(policy, obs_data, action_data, epochs=bc_epochs))

    for iteration in range(iterations):
        added_obs, added_actions = [], []
        returns = []
        for _ in range(episodes_per_iteration):
            obs, _ = learner_env.reset(options=sample_episode_options(rng, paths, wind_limit))
            total_reward = 0.0
            while True:
                student_action, _, _ = policy.act(obs, deterministic=True)
                next_obs, reward, terminated, truncated, info = learner_env.step(student_action)
                added_obs.append(obs.copy())
                added_actions.append(info["expert_action"].copy())
                total_reward += reward
                obs = next_obs
                if terminated or truncated:
                    break
            returns.append(total_reward)

        if added_obs:
            obs_data = np.concatenate((obs_data, np.asarray(added_obs, dtype=np.float32)), axis=0)
            action_data = np.concatenate((action_data, np.asarray(added_actions, dtype=np.float32)), axis=0)
        history["dagger_episodes"].append({
            "iteration": iteration + 1,
            "returns": returns,
            "dataset_size": len(obs_data),
        })
        history["bc_loss"].extend(train_behavior_cloning(
            policy, obs_data, action_data, epochs=bc_epochs))
    return history


def train_ppo(policy, env, paths, total_steps, config=None, wind_limit=5.0, seed=0):
    """On-policy PPO fine-tuning with GAE and bounded Gaussian actions."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if not np.isfinite(wind_limit) or wind_limit < 0:
        raise ValueError("wind_limit must be finite and non-negative")
    config = config or PPOConfig()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    obs, _ = env.reset(options=sample_episode_options(rng, paths, wind_limit))
    history = {"updates": []}
    steps_done = 0

    while steps_done < total_steps:
        observations, actions, log_probs, rewards = [], [], [], []
        values, next_values, dones = [], [], []
        update_steps = min(config.rollout_steps, total_steps - steps_done)
        episode_returns = []
        episode_return = 0.0

        for _ in range(update_steps):
            action, log_prob, value = policy.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if terminated:
                next_value = 0.0
            else:
                with torch.no_grad():
                    next_value = float(policy.value(
                        torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0))[0].item())

            observations.append(obs)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            values.append(value)
            next_values.append(next_value)
            dones.append(done)
            episode_return += reward
            obs = next_obs
            steps_done += 1

            if done:
                episode_returns.append(episode_return)
                episode_return = 0.0
                obs, _ = env.reset(options=sample_episode_options(rng, paths, wind_limit))

        obs_tensor = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
        action_tensor = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
        old_log_prob_tensor = torch.as_tensor(log_probs, dtype=torch.float32)
        value_tensor = torch.as_tensor(values, dtype=torch.float32)
        reward_array = np.asarray(rewards, dtype=np.float32)
        next_value_array = np.asarray(next_values, dtype=np.float32)
        done_array = np.asarray(dones, dtype=np.float32)

        advantages = np.zeros_like(reward_array)
        gae = 0.0
        for index in reversed(range(update_steps)):
            delta = reward_array[index] + config.gamma * next_value_array[index] - value_tensor[index].item()
            gae = delta + config.gamma * config.gae_lambda * (1.0 - done_array[index]) * gae
            advantages[index] = gae
        returns = advantages + value_tensor.numpy()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantage_tensor = torch.as_tensor(advantages, dtype=torch.float32)
        return_tensor = torch.as_tensor(returns, dtype=torch.float32)

        batch_size = min(config.minibatch_size, update_steps)
        losses = []
        for _ in range(config.update_epochs):
            indices = torch.randperm(update_steps)
            for start in range(0, update_steps, batch_size):
                batch = indices[start:start + batch_size]
                log_prob, entropy, value = policy.evaluate_actions(obs_tensor[batch], action_tensor[batch])
                ratio = torch.exp(log_prob - old_log_prob_tensor[batch])
                unclipped = ratio * advantage_tensor[batch]
                clipped = torch.clamp(ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.mean((value - return_tensor[batch]) ** 2)
                entropy_loss = entropy.mean()
                loss = actor_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
                optimizer.step()
                losses.append(float(loss.detach()))

        history["updates"].append({
            "steps": steps_done,
            "mean_loss": float(np.mean(losses)),
            "mean_return": float(np.mean(episode_returns)) if episode_returns else None,
        })
    return history
