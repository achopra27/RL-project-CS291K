"""Behavior cloning, DAgger aggregation and PPO fine-tuning.

Includes randomized 3D path generation, wind schedule construction,
and dataset save/load for resumable training.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import WindSchedule
from .interface import ACTION_DIM

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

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
    #: Trust-region guard: stop the inner update epochs once the mean
    #: approximate KL divergence between the pre-update policy and the
    #: post-update policy exceeds this.  ``None`` disables early stopping.
    #: A small value (e.g. 0.01-0.03) keeps PPO from drifting away from a
    #: warm-started behaviour-cloning policy.
    target_kl: float | None = 0.02
    #: KL-divergence penalty coefficient.  When > 0 and a ``reference_policy``
    #: is supplied to :func:`train_ppo`, the analytical KL(current || reference)
    #: at each observation is subtracted from the environment reward:
    #:   reward_t = r_env - kl_coef * KL(pi_current || pi_reference)
    #: This anchors fine-tuning to the behaviour-cloning policy (RLHF-style
    #: regularisation).  ``0.0`` disables the penalty (default).
    kl_coef: float = 0.0


# ---------------------------------------------------------------------------
# Randomised path generation
# ---------------------------------------------------------------------------

#: Altitude constraints derived from the Envelope at planning bank (40 deg):
#:   climb ~4.4 m/s at Va=15 → ~30m in a 100m leg (~6.7s)
#:   descent ~0.8 m/s idle glide → ~5m in that same leg
#: We use conservative limits that the planner can always satisfy.
ALT_CLIMB_MAX = 20.0   # [m] max altitude gain per leg
ALT_DESCEND_MAX = 10.0  # [m] max altitude loss per leg (positive number)
LEG_LENGTH_MIN = 150.0  # [m]
LEG_LENGTH_MAX = 160.0 # [m]
BASE_ALTITUDE = 100.0  # [m] starting altitude (up-positive)
NUM_LEGS = 4           # number of legs per route (= NUM_LEGS+1 corners)


def _max_turn_angle(leg_length, Va=15.0, bank_rad=np.radians(40.0)):
    """Maximum course change that fits a turn within the given leg length.

    At planning bank, the turn radius in still air is R = Va^2 / (g tan(bank)).
    The chord consumed on each adjacent leg for a symmetric turn of angle theta
    is approximately R * tan(theta/2). We need that to fit within half the
    shorter leg.
    """
    g = 9.81
    R = Va ** 2 / (g * np.tan(bank_rad))
    max_half = np.arctan(leg_length / (2.0 * R))
    return float(min(2.0 * max_half, np.pi * 0.85))


def _max_descent_for_leg(leg_length, Va=15.0):
    """Max feasible descent (m, positive) for a leg of given ground length."""
    descent_rate = 0.8
    leg_time = leg_length / Va
    return min(ALT_DESCEND_MAX, descent_rate * leg_time * 0.9)


def _max_climb_for_leg(leg_length, Va=15.0):
    """Max feasible climb (m) for a leg of given ground length."""
    climb_rate = 4.0
    leg_time = leg_length / Va
    return min(ALT_CLIMB_MAX, climb_rate * leg_time * 0.9)


def generate_random_corners(rng, num_legs=NUM_LEGS, base_alt=BASE_ALTITUDE):
    """Generate a random 3D corner sequence for path planning.

    Returns a list of (north, east, altitude_up) tuples with num_legs + 1 entries.
    """
    corners = [(0.0, 0.0, base_alt)]
    heading = rng.uniform(-np.pi, np.pi)
    current_alt = base_alt

    for i in range(num_legs):
        leg_len = rng.uniform(LEG_LENGTH_MIN, LEG_LENGTH_MAX)
        if i > 0:
            max_angle = _max_turn_angle(leg_len)
            turn_angle = rng.uniform(-max_angle, max_angle)
            heading += turn_angle
        max_climb = _max_climb_for_leg(leg_len)
        max_descend = _max_descent_for_leg(leg_len)
        headroom_up = min(max_climb, 200.0 - current_alt)
        headroom_down = min(max_descend, current_alt - 50.0)
        dh = rng.uniform(-headroom_down, headroom_up)
        current_alt += dh
        n = corners[-1][0] + leg_len * np.cos(heading)
        e = corners[-1][1] + leg_len * np.sin(heading)
        corners.append((float(n), float(e), float(current_alt)))
    return corners


def build_random_path_pool(num_paths, plan_wind=(0.0, 0.0), seed=42):
    """Build a pool of randomised 3D planned paths.

    Each path has 4 legs with random turn angles and altitude changes.
    Paths that fail to plan are silently re-sampled.
    """
    from benders.planning import PlanningError, plan

    rng = np.random.default_rng(seed)
    paths = []
    attempts = 0
    max_attempts = num_paths * 10
    while len(paths) < num_paths and attempts < max_attempts:
        attempts += 1
        corners = generate_random_corners(rng)
        try:
            path = plan(corners, wind=plan_wind)
            paths.append(path)
        except (PlanningError, ValueError):
            continue
    if len(paths) < num_paths:
        raise RuntimeError(
            f"Could only plan {len(paths)}/{num_paths} paths after "
            f"{max_attempts} attempts."
        )
    return paths


def build_default_paths(plan_wind=(0.0, 0.0), num_random=8, seed=42):
    """Build a path pool: 2 fixed reference routes + randomised 3D routes."""
    from benders.planning import plan

    fixed_corners = [
        [(0.0, 0.0, 100.0), (300.0, 0.0, 100.0), (300.0, 300.0, 100.0),
         (600.0, 300.0, 100.0)],
        [(0.0, 0.0, 100.0), (250.0, 0.0, 100.0), (250.0, -250.0, 100.0),
         (500.0, -250.0, 100.0)],
    ]
    paths = [plan(corners, wind=plan_wind) for corners in fixed_corners]
    if num_random > 0:
        paths.extend(build_random_path_pool(
            num_random, plan_wind=plan_wind, seed=seed))
    return paths


# ---------------------------------------------------------------------------
# Wind schedule generation
# ---------------------------------------------------------------------------

def random_wind_schedule(rng, path, forecast_limit=5.0,
                         drift_magnitude=3.0, drift_interval=(8.0, 12.0),
                         drift_duration=(3.0, 8.0)):
    """Create a WindSchedule with forecast-relative initial wind + slow drifts.

    Parameters
    ----------
    rng : np.random.Generator
    path : PlannedPath
        Used to get the planning forecast and episode duration.
    forecast_limit : float
        Max offset from the path's planning wind for the initial wind [m/s].
    drift_magnitude : float
        Max NE delta per drift event [m/s].
    drift_interval : (float, float)
        (min, max) seconds between drift events.
    drift_duration : (float, float)
        (min, max) seconds for each drift transition.
    """
    forecast = np.asarray(path.wind[:2], dtype=float)
    initial_ne = forecast + rng.uniform(-forecast_limit, forecast_limit, 2)
    initial = np.array([initial_ne[0], initial_ne[1], 0.0], dtype=float)

    changes = []
    t = rng.uniform(*drift_interval)  # first change after some delay
    horizon = getattr(path, "t_total", 60.0) * 2.0 + 10.0
    while t < horizon:
        dur = rng.uniform(*drift_duration)
        dn = rng.uniform(-drift_magnitude, drift_magnitude)
        de = rng.uniform(-drift_magnitude, drift_magnitude)
        changes.append((float(t), float(dur), float(dn), float(de)))
        t += rng.uniform(*drift_interval)

    return WindSchedule(initial=initial, changes=changes)


def _try_random_path(rng, plan_wind, max_attempts=3):
    """Try to plan a fresh random path.  Returns the path, or ``None``."""
    from benders.planning import PlanningError, plan

    for _ in range(max_attempts):
        corners = generate_random_corners(rng)
        try:
            return plan(corners, wind=plan_wind)
        except (PlanningError, ValueError):
            continue
    return None


def _format_corners(path):
    """Return a human-readable string of the path's waypoint corners."""
    wps = path.waypoints
    # Sample the first, every ~quarter, and last waypoint
    n = len(wps)
    indices = sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})
    parts = []
    for i in indices:
        n_m, e_m, d_m = wps[i]
        parts.append(f"({n_m:+7.1f}N, {e_m:+7.1f}E, {-d_m:6.1f}m up)")
    return " → ".join(parts)


def sample_episode_options(rng, fallback_paths, plan_wind=(0.0, 0.0),
                           forecast_limit=5.0, drift_magnitude=2.0,
                           verbose=False):
    """Pick a path for one episode and pair it with a random wind schedule.

    First tries to plan a *fresh* random path (up to 3 attempts).  On failure
    falls back to a randomly chosen entry from ``fallback_paths``.  If
    ``verbose`` is ``True`` the selected path's corners are printed.
    """
    if not fallback_paths:
        raise ValueError("at least one fallback path is required")

    path = _try_random_path(rng, plan_wind)
    source = "random"
    if path is None:
        path = fallback_paths[int(rng.integers(len(fallback_paths)))]
        source = "fallback"

    if verbose:
        print(f"  path ({source}): {_format_corners(path)}  "
              f"[{path.t_total:.1f}s planned]")

    schedule = random_wind_schedule(
        rng, path, forecast_limit=forecast_limit,
        drift_magnitude=drift_magnitude)
    seed = int(rng.integers(0, 2**31 - 1))
    return {
        "path": path,
        "wind_schedule": schedule,
        "sim_seed": seed,
        "sensor_seed": seed + 1,
    }


# ---------------------------------------------------------------------------
# Dataset save / load
# ---------------------------------------------------------------------------

def save_dataset(path, observations, actions, metadata=None):
    """Save a DAgger dataset as a compressed .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        metadata=np.array([metadata or {}]),  # wrap dict for numpy storage
    )


def load_dataset(path):
    """Load a dataset saved by :func:`save_dataset`.

    Returns (observations, actions) as float32 arrays.
    """
    data = np.load(path, allow_pickle=True)
    return data["observations"], data["actions"]


# ---------------------------------------------------------------------------
# Expert data collection
# ---------------------------------------------------------------------------

def collect_expert_data(env, episodes, paths, rng,
                        plan_wind=(0.0, 0.0),
                        forecast_limit=5.0, drift_magnitude=2.0,
                        verbose=False):
    """Collect state/action demonstrations by executing the classical controller."""
    observations, actions, episode_returns = [], [], []
    for ep in range(episodes):
        if verbose:
            print(f"[expert {ep + 1}/{episodes}]")
        opts = sample_episode_options(
            rng, paths, plan_wind=plan_wind,
            forecast_limit=forecast_limit,
            drift_magnitude=drift_magnitude,
            verbose=verbose)
        obs, _ = env.reset(options=opts)
        total_reward = 0.0
        while True:
            next_obs, reward, terminated, truncated, info = env.step(
                np.zeros(ACTION_DIM, dtype=np.float32))
            observations.append(obs.copy())
            actions.append(info["expert_action"].copy())
            total_reward += reward
            obs = next_obs
            if terminated or truncated:
                break
        episode_returns.append(total_reward)
    return (np.asarray(observations, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            episode_returns)



# ---------------------------------------------------------------------------
# Behavior cloning
# ---------------------------------------------------------------------------

def train_behavior_cloning(policy, observations, actions, epochs=10,
                           batch_size=256, learning_rate=3e-4):
    """Fit the policy actor to normalized expert actions."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if len(observations) == 0 or len(observations) != len(actions):
        raise ValueError(
            "behavior-cloning data must contain matching non-empty "
            "observations and actions")
    device = next(policy.actor.parameters()).device
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=learning_rate)
    obs_tensor = torch.as_tensor(observations, dtype=torch.float32,
                                 device=device)
    action_tensor = torch.as_tensor(actions, dtype=torch.float32,
                                    device=device)
    losses = []
    for _ in range(epochs):
        indices = torch.randperm(len(obs_tensor))
        epoch_losses = []
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            prediction = torch.tanh(policy.actor(obs_tensor[batch]))
            loss = torch.mean(torch.sum((prediction - action_tensor[batch]) ** 2, dim=-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
    return losses


# ---------------------------------------------------------------------------
# DAgger with dataset resume
# ---------------------------------------------------------------------------

def train_dagger(
    policy,
    expert_env,
    learner_env,
    paths,
    initial_episodes=5,
    iterations=5,
    episodes_per_iteration=2,
    bc_epochs=10,
    plan_wind=(0.0, 0.0),
    forecast_limit=5.0,
    drift_magnitude=2.0,
    seed=0,
    dataset_path=None,
    resume_dataset=None,
    verbose=False,
):
    """Warm-start with expert demonstrations, then aggregate learner-state labels.

    Parameters
    ----------
    dataset_path : str or Path, optional
        If given, the aggregated dataset is saved here after each DAgger
        iteration (and after initial BC).
    resume_dataset : str or Path, optional
        If given, load this .npz dataset instead of collecting initial expert
        episodes.  ``initial_episodes`` is then ignored and the DAgger loop
        starts from the loaded dataset.
    verbose : bool
        Print per-episode path corners and training progress.
    """
    if iterations < 0 or episodes_per_iteration < 1 or bc_epochs < 1:
        raise ValueError(
            "episodes_per_iteration and bc_epochs must be positive; "
            "iterations may be zero")
    rng = np.random.default_rng(seed)

    if resume_dataset is not None:
        obs_data, action_data = load_dataset(resume_dataset)
        print(f"Resumed dataset from {resume_dataset}: "
              f"{len(obs_data)} transitions")
        expert_returns = []
    else:
        if initial_episodes < 1:
            raise ValueError("initial_episodes must be positive")
        obs_data, action_data, expert_returns = collect_expert_data(
            expert_env, initial_episodes, paths, rng,
            plan_wind=plan_wind,
            forecast_limit=forecast_limit, drift_magnitude=drift_magnitude,
            verbose=verbose)

    history = {
        "bc_loss": [],
        "expert_returns": expert_returns,
        "dagger_episodes": [],
    }
    history["bc_loss"].extend(
        train_behavior_cloning(policy, obs_data, action_data, epochs=bc_epochs))

    if dataset_path is not None:
        save_dataset(dataset_path, obs_data, action_data,
                     {"stage": "initial_bc", "size": len(obs_data)})

    for iteration in range(iterations):
        added_obs, added_actions = [], []
        returns = []
        for ep in range(episodes_per_iteration):
            if verbose:
                print(f"[DAgger iter {iteration + 1} episode "
                      f"{ep + 1}/{episodes_per_iteration}]")
            opts = sample_episode_options(
                rng, paths, plan_wind=plan_wind,
                forecast_limit=forecast_limit,
                drift_magnitude=drift_magnitude,
                verbose=verbose)
            obs, _ = learner_env.reset(options=opts)
            total_reward = 0.0
            while True:
                student_action, _, _ = policy.act(obs, deterministic=True)
                next_obs, reward, terminated, truncated, info = \
                    learner_env.step(student_action)
                added_obs.append(obs.copy())
                added_actions.append(info["expert_action"].copy())
                total_reward += reward
                obs = next_obs
                if terminated or truncated:
                    break
            returns.append(total_reward)

        if added_obs:
            obs_data = np.concatenate(
                (obs_data, np.asarray(added_obs, dtype=np.float32)), axis=0)
            action_data = np.concatenate(
                (action_data, np.asarray(added_actions, dtype=np.float32)),
                axis=0)
        history["dagger_episodes"].append({
            "iteration": iteration + 1,
            "returns": returns,
            "dataset_size": len(obs_data),
        })
        history["bc_loss"].extend(
            train_behavior_cloning(
                policy, obs_data, action_data, epochs=bc_epochs))

        if dataset_path is not None:
            save_dataset(dataset_path, obs_data, action_data, {
                "stage": f"dagger_iter_{iteration + 1}",
                "size": len(obs_data),
            })
            print(f"DAgger iter {iteration + 1}: dataset {len(obs_data)} "
                  f"transitions saved to {dataset_path}")

    return history



# ---------------------------------------------------------------------------
# PPO fine-tuning with checkpoint support
# ---------------------------------------------------------------------------

def _analytical_kl(current, reference, observations):
    """Analytical KL(current || reference) for tanh-squashed Gaussian policies.

    Because tanh is a monotone bijection, the KL of the pushforward (action)
    distributions equals the KL of the latent (pre-tanh) Gaussians.  For
    diagonal Gaussians this has a closed-form:

        KL = sum_d [ log_std_ref_d - log_std_cur_d
                    + (exp(2*log_std_cur_d) + (mu_cur_d - mu_ref_d)^2
                      - exp(2*log_std_ref_d)) / (2*exp(2*log_std_ref_d))
                    - 0.5 ]

    Parameters
    ----------
    current, reference : ActorCritic modules
        The current (being trained) and frozen reference policy.
    observations : Tensor of shape (B, obs_dim)
        Batch of observations at which to evaluate the divergence.

    Returns
    -------
    Tensor of shape (B,) — per-observation KL divergence (non-negative).
    """
    with torch.no_grad():
        mu_cur = current.actor(observations)
        mu_ref = reference.actor(observations)
        log_std_cur = torch.clamp(current.log_std, -5.0, 1.0)
        log_std_ref = torch.clamp(reference.log_std, -5.0, 1.0)

        var_cur = torch.exp(2.0 * log_std_cur)
        var_ref = torch.exp(2.0 * log_std_ref)

        # KL(P || Q) where P = current, Q = reference
        # = log(sigma_Q / sigma_P) + (sigma_P^2 + (mu_P - mu_Q)^2 - sigma_Q^2) / (2*sigma_Q^2) - 0.5
        kl = ((log_std_ref - log_std_cur)
              + (var_cur + (mu_cur - mu_ref) ** 2 - var_ref)
              / (2.0 * var_ref)
              - 0.5)
        return kl.sum(dim=-1).clamp(min=0.0)


def train_ppo(policy, env, paths, total_steps, config=None,
              plan_wind=(0.0, 0.0),
              forecast_limit=5.0, drift_magnitude=2.0, seed=0,
              checkpoint_callback=None, verbose=False,
              reference_policy=None):
    """On-policy PPO fine-tuning with GAE, bounded Gaussian actions, and
    optional KL-divergence reward penalty.

    Parameters
    ----------
    reference_policy : ActorCritic, optional
        A frozen copy of the behaviour-cloning policy.  When supplied together
        with ``config.kl_coef > 0``, the analytical KL(current || reference) is
        computed at each observation during rollout collection and subtracted
        from the environment reward:

            reward_t = r_env - kl_coef * KL(π_current ‖ π_reference)

        This RLHF-style penalty prevents the policy from drifting far from the
        BC warm-start.  The reference policy's parameters are never updated.
    checkpoint_callback : callable, optional
        Called as ``checkpoint_callback(policy, state_dict)`` after each PPO
        update.  ``state_dict`` contains everything needed for resume:
        optimizer, rng state, steps completed, history.
    verbose : bool
        Print per-episode path corners when a new episode starts.

    The KL divergence between the pre-update policy and the policy after each
    inner update epoch is tracked (``approx_kl``, a k3 estimator derived from the
    clipped probability ratio).  When ``config.target_kl`` is set and a full
    epoch's mean KL exceeds it, remaining update epochs are skipped for that
    batch (trust-region early stopping).  This is *separate* from the
    ``kl_coef`` reward penalty — both mechanisms anchor fine-tuning but operate
    at different levels (loss vs. reward).
    """
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    config = config or PPOConfig()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    device = next(policy.parameters()).device
    # Freeze reference policy for KL penalty (no gradients, no updates).
    use_kl_penalty = (reference_policy is not None and config.kl_coef > 0.0)
    if use_kl_penalty:
        reference_policy = reference_policy.to(device)
        reference_policy.eval()
        for param in reference_policy.parameters():
            param.requires_grad = False
    obs, _ = env.reset(options=sample_episode_options(
        rng, paths, plan_wind=plan_wind,
        forecast_limit=forecast_limit,
        drift_magnitude=drift_magnitude, verbose=verbose))
    history = {"updates": []}
    steps_done = 0

    while steps_done < total_steps:
        observations, actions, log_probs, rewards = [], [], [], []
        values, next_values, dones = [], [], []
        update_steps = min(config.rollout_steps, total_steps - steps_done)
        episode_returns = []
        episode_return = 0.0

        kl_penalties = []  # track per-step KL for diagnostics
        for _ in range(update_steps):
            action, log_prob, value = policy.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            # --- KL-divergence reward penalty (RLHF-style) ---
            if use_kl_penalty:
                obs_tensor = torch.as_tensor(
                    obs, dtype=torch.float32, device=device).unsqueeze(0)
                kl_val = _analytical_kl(policy, reference_policy,
                                        obs_tensor).item()
                kl_penalties.append(kl_val)
                reward = reward - config.kl_coef * kl_val
            if terminated:
                next_value = 0.0
            else:
                with torch.no_grad():
                    next_value = float(policy.value(
                        torch.as_tensor(next_obs, dtype=torch.float32,
                                       device=device).unsqueeze(0))[0].item())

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
                obs, _ = env.reset(options=sample_episode_options(
                    rng, paths, plan_wind=plan_wind,
                    forecast_limit=forecast_limit,
                    drift_magnitude=drift_magnitude,
                    verbose=verbose))

        obs_tensor = torch.as_tensor(
            np.asarray(observations), dtype=torch.float32,
            device=device)
        action_tensor = torch.as_tensor(
            np.asarray(actions), dtype=torch.float32,
            device=device)
        old_log_prob_tensor = torch.as_tensor(
            log_probs, dtype=torch.float32,
            device=device)
        value_tensor = torch.as_tensor(values, dtype=torch.float32,
                                       device=device)
        reward_array = np.asarray(rewards, dtype=np.float32)
        next_value_array = np.asarray(next_values, dtype=np.float32)
        done_array = np.asarray(dones, dtype=np.float32)

        advantages = np.zeros_like(reward_array)
        gae = 0.0
        value_cpu = value_tensor.detach().cpu().numpy()
        for index in reversed(range(update_steps)):
            delta = (reward_array[index]
                     + config.gamma * next_value_array[index]
                     - value_cpu[index])
            gae = (delta + config.gamma * config.gae_lambda
                   * (1.0 - done_array[index]) * gae)
            advantages[index] = gae
        returns = advantages + value_cpu
        advantages = ((advantages - advantages.mean())
                      / (advantages.std() + 1e-8))
        advantage_tensor = torch.as_tensor(
            advantages, dtype=torch.float32, device=device)
        return_tensor = torch.as_tensor(
            returns, dtype=torch.float32, device=device)

        batch_size = min(config.minibatch_size, update_steps)
        losses = []
        mean_kl = None
        for _ in range(config.update_epochs):
            indices = torch.randperm(update_steps)
            kl_values = []
            for start in range(0, update_steps, batch_size):
                batch = indices[start:start + batch_size]
                log_prob, entropy, value = policy.evaluate_actions(
                    obs_tensor[batch], action_tensor[batch])
                ratio = torch.exp(log_prob - old_log_prob_tensor[batch])
                unclipped = ratio * advantage_tensor[batch]
                clipped = torch.clamp(
                    ratio, 1.0 - config.clip_ratio,
                    1.0 + config.clip_ratio)
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.mean(
                    (value - return_tensor[batch]) ** 2)
                entropy_loss = entropy.mean()
                loss = (actor_loss
                        + config.value_coefficient * value_loss
                        - config.entropy_coefficient * entropy_loss)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    policy.parameters(), config.max_grad_norm)
                optimizer.step()
                losses.append(float(loss.detach()))
                # Unbiased low-variance (k3) estimator of KL(old || new) from
                # the pre-update probability ratio; measures how far this
                # minibatch moved the policy in policy-parameter space.
                kl_values.append(float(
                    ((ratio - 1.0) - torch.log(ratio)).mean().detach()))

            mean_kl = float(np.mean(kl_values))
            if config.target_kl is not None and mean_kl > config.target_kl:
                break

        history["updates"].append({
            "steps": steps_done,
            "mean_loss": float(np.mean(losses)),
            "approx_kl": mean_kl,
            "mean_kl_penalty": (float(np.mean(kl_penalties))
                                if kl_penalties else None),
            "mean_return": (float(np.mean(episode_returns))
                           if episode_returns else None),
        })

        if checkpoint_callback is not None:
            checkpoint_callback(policy, {
                "stage": "ppo",
                "steps": steps_done,
                "optimizer_state": optimizer.state_dict(),
                "history": history,
                "numpy_rng_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
            })

    return history
