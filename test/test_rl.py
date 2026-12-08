"""Tests for the fixed-path RL environment and policy action interface."""
import numpy as np
import pytest

from benders.planning import PlannedPath
from rl.env import ACTION_DIM, OBSERVATION_DIM, FixedPathEnv
from rl.policy import ActorCritic, PolicyConfig, load_policy, save_policy

TRIM = {
    "elevator": np.radians(0.935),
    "aileron": 0.0,
    "throttle": 0.2307,
    "alpha": np.radians(3.24),
    "beta": 0.0,
    "roll": 0.0,
    "pitch": np.radians(3.24),
    "Va": 15.0,
}


def straight_path():
    waypoints = np.array([
        [0.0, 0.0, -100.0],
        [100.0, 0.0, -100.0],
        [200.0, 0.0, -100.0],
    ])
    return PlannedPath(waypoints=waypoints, t=np.array([0.0, 5.0, 10.0]),
                       t_total=10.0, wind=(0.0, 0.0))


def test_action_encoding_round_trips_center_and_limits():
    theta_mid = np.radians(2.5)
    np.testing.assert_allclose(FixedPathEnv.encode_action(0.0, theta_mid, 15.0), [0.0, 0.0, 0.0], atol=1e-6)
    action = FixedPathEnv.encode_action(np.radians(42), np.radians(25), 18.0)
    assert action == pytest.approx([1.0, 1.0, 1.0])
    phi, theta, va = FixedPathEnv.decode_action(action)
    assert phi == pytest.approx(np.radians(42))
    assert theta == pytest.approx(np.radians(25))
    assert va == pytest.approx(18.0)


def test_policy_episode_uses_fixed_path_and_returns_finite_observations():
    path = straight_path()
    env = FixedPathEnv(path, controller="policy", estimator=True, sensors=False,
                       max_episode_seconds=1.0, trim=TRIM)
    try:
        obs, _ = env.reset(seed=3, options={"wind": (2.0, -1.0)})
        assert obs.shape == (OBSERVATION_DIM,)
        assert env.observation_space.contains(obs)
        next_obs, reward, terminated, truncated, _ = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        assert next_obs.shape == (OBSERVATION_DIM,)
        assert np.all(np.isfinite(next_obs))
        assert np.isfinite(reward)
        assert not terminated and not truncated
        assert env.path is path
    finally:
        env.close()


def test_classical_controller_provides_labels_in_policy_action_space():
    env = FixedPathEnv(straight_path(), controller="classical", estimator=False,
                       sensors=False, max_episode_seconds=1.0, trim=TRIM)
    try:
        env.reset(seed=2)
        _, _, _, _, info = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        expert_action = info["expert_action"]
        assert expert_action.shape == (ACTION_DIM,)
        assert env.action_space.contains(expert_action)
    finally:
        env.close()


def test_dagger_query_reuses_the_observation_sample():
    env = FixedPathEnv(straight_path(), controller="policy", query_expert=True,
                       estimator=False, sensors=True, max_episode_seconds=1.0, trim=TRIM)
    try:
        env.reset(seed=5)
        calls = 0
        measure = env.sensors.measure

        def count_measurements(sim):
            nonlocal calls
            calls += 1
            return measure(sim)

        env.sensors.measure = count_measurements
        _, _, _, _, info = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        assert calls == 1
        assert info["expert_action"].shape == (ACTION_DIM,)
    finally:
        env.close()


def test_actor_critic_returns_bounded_actions_and_finite_values():
    policy = ActorCritic(PolicyConfig(hidden_sizes=(16, 16)))
    action, log_prob, value = policy.act(np.zeros(OBSERVATION_DIM, dtype=np.float32))
    assert action.shape == (ACTION_DIM,)
    assert np.all(np.isfinite(action))
    assert np.all(action >= -1.0) and np.all(action <= 1.0)
    assert np.isfinite(log_prob) and np.isfinite(value)


def test_policy_checkpoint_round_trip_preserves_interface(tmp_path):
    policy = ActorCritic(PolicyConfig(hidden_sizes=(16, 16)))
    checkpoint = tmp_path / "policy.pt"
    save_policy(policy, checkpoint)
    loaded, metadata = load_policy(checkpoint)
    assert metadata == {}
    np.testing.assert_allclose(
        loaded.deterministic_action(np.zeros(OBSERVATION_DIM, dtype=np.float32)),
        policy.deterministic_action(np.zeros(OBSERVATION_DIM, dtype=np.float32)),
        atol=1e-6,
    )


def test_wind_schedule_constant_and_ramping():
    from rl.env import WindSchedule
    # Constant wind
    ws = WindSchedule.constant(np.array([3.0, -2.0, 0.0]))
    np.testing.assert_allclose(ws.wind_at(0.0), [3.0, -2.0, 0.0])
    np.testing.assert_allclose(ws.wind_at(100.0), [3.0, -2.0, 0.0])

    # Single ramp: at t=10, ramp 5s adding (1.0, -1.0)
    ws2 = WindSchedule(
        initial=np.array([0.0, 0.0, 0.0]),
        changes=[(10.0, 5.0, 1.0, -1.0)],
    )
    np.testing.assert_allclose(ws2.wind_at(5.0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(ws2.wind_at(12.5), [0.5, -0.5, 0.0])
    np.testing.assert_allclose(ws2.wind_at(20.0), [1.0, -1.0, 0.0])


def test_wind_schedule_episode_evolves_wind():
    """Environment wind should change mid-episode with a WindSchedule."""
    from rl.env import WindSchedule
    path = straight_path()
    ws = WindSchedule(
        initial=np.array([0.0, 0.0, 0.0]),
        changes=[(0.05, 0.01, 5.0, 0.0)],  # ramp after 5 steps
    )
    env = FixedPathEnv(path, controller="policy", estimator=True,
                       sensors=False, max_episode_seconds=1.0, trim=TRIM)
    try:
        env.reset(seed=1, options={"wind_schedule": ws})
        # Step a few times; wind should change
        for _ in range(20):
            env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        # After the ramp, wind should be ~5 m/s north
        assert env.wind[0] > 4.0
    finally:
        env.close()


def test_observation_dim_is_30():
    """Verify the observation space has the expected 30 features."""
    assert OBSERVATION_DIM == 30

def test_expert_labels_do_not_wind_up_while_policy_flies():
    """The policy pitches down; the expert's labels must track the state, not saturate."""
    env = FixedPathEnv(straight_path(), controller="policy", query_expert=True,
                       estimator=False, sensors=False, max_episode_seconds=3.0, trim=TRIM)
    try:
        env.reset(seed=4)
        nose_down = FixedPathEnv.encode_action(0.0, np.radians(-5.0), 15.0)
        labels = []
        while True:
            _, _, terminated, truncated, info = env.step(nose_down)
            labels.append(FixedPathEnv.decode_action(info["expert_action"])[1])
            if terminated or truncated:
                break
        assert env.expert.longitudinal.mode.value == "hold"
        assert env.expert.longitudinal.altitude.integral == 0.0
        assert env.expert.course.integral == 0.0
        # the altitude error grows, so the label asks for more pitch, but stays proportional
        assert labels[-1] > labels[0]
        assert np.degrees(max(labels)) < 20.0
    finally:
        env.close()


def test_analytical_kl_zero_when_policy_equals_reference():
    """KL(current || reference) must be exactly 0 when they share parameters."""
    import torch

    from rl.training import _analytical_kl

    policy = ActorCritic(PolicyConfig(hidden_sizes=(16, 16)))
    # Use the exact same policy as reference — KL must be 0.
    reference = ActorCritic(PolicyConfig(hidden_sizes=(16, 16)))
    # Copy parameters so both have identical weights.
    import copy
    reference = copy.deepcopy(policy)

    obs = torch.randn(4, 30, dtype=torch.float32)
    kl = _analytical_kl(policy, reference, obs)
    assert torch.allclose(kl, torch.zeros(4), atol=1e-6)


def test_analytical_kl_positive_when_policies_differ():
    """KL must be strictly positive when policies have different parameters."""
    import copy

    import torch

    from rl.training import _analytical_kl

    policy = ActorCritic(PolicyConfig(hidden_sizes=(16, 16)))
    reference = copy.deepcopy(policy)
    # Perturb the actor weights of the reference to make them differ.
    with torch.no_grad():
        for p in reference.actor.parameters():
            p.add_(torch.randn_like(p) * 0.5)

    obs = torch.randn(4, 30, dtype=torch.float32)
    kl = _analytical_kl(policy, reference, obs)
    assert torch.all(kl > 0.0)
    # KL should be non-negative by construction
    assert torch.all(kl >= 0.0)
