"""Train a fixed-path follower with DAgger/BC and PPO."""
import argparse
from pathlib import Path

import torch

from .env import FixedPathEnv
from .policy import ActorCritic, PolicyConfig, load_policy, save_policy
from .training import PPOConfig, build_default_paths, train_dagger, train_ppo


def _paths(args):
    return build_default_paths((args.plan_wind_n, args.plan_wind_e))


def _dagger(args):
    torch.manual_seed(args.seed)
    paths = _paths(args)
    policy = ActorCritic(PolicyConfig())
    expert_env = FixedPathEnv(paths[0], controller="classical", query_expert=True)
    learner_env = FixedPathEnv(paths[0], controller="policy", query_expert=True)
    try:
        history = train_dagger(
            policy,
            expert_env,
            learner_env,
            paths,
            initial_episodes=args.initial_episodes,
            iterations=args.iterations,
            episodes_per_iteration=args.episodes_per_iteration,
            bc_epochs=args.bc_epochs,
            wind_limit=args.wind_limit,
            seed=args.seed,
        )
    finally:
        expert_env.close()
        learner_env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_policy(policy, output, {"stage": "dagger_bc", "history": history})
    print(f"Saved DAgger/BC policy: {output}")
    print(f"Aggregated demonstrations: {history['dagger_episodes'][-1]['dataset_size'] if history['dagger_episodes'] else 'initial BC only'}")


def _ppo(args):
    paths = _paths(args)
    policy, metadata = load_policy(args.checkpoint)
    env = FixedPathEnv(paths[0], controller="policy")
    try:
        history = train_ppo(
            policy, env, paths, total_steps=args.steps,
            config=PPOConfig(rollout_steps=args.rollout_steps),
            wind_limit=args.wind_limit, seed=args.seed,
        )
    finally:
        env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_policy(policy, output, {
        "stage": "ppo_finetuning",
        "initial_checkpoint": str(args.checkpoint),
        "initial_metadata": metadata,
        "history": history,
    })
    print(f"Saved PPO policy: {output}")
    if history["updates"]:
        print(f"Completed environment steps: {history['updates'][-1]['steps']}")


def _add_common(parser):
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plan-wind-n", type=float, default=0.0)
    parser.add_argument("--plan-wind-e", type=float, default=0.0)
    parser.add_argument("--wind-limit", type=float, default=5.0)


def main(argv=None):
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    dagger = commands.add_parser("dagger", help="collect expert labels and train a BC policy")
    _add_common(dagger)
    dagger.add_argument("--initial-episodes", type=int, default=5)
    dagger.add_argument("--iterations", type=int, default=5)
    dagger.add_argument("--episodes-per-iteration", type=int, default=2)
    dagger.add_argument("--bc-epochs", type=int, default=10)
    dagger.add_argument("--output", default="bendersetal/rl/models/dagger_policy.pt")
    dagger.set_defaults(run=_dagger)

    ppo = commands.add_parser("ppo", help="fine-tune a DAgger/BC checkpoint with PPO")
    _add_common(ppo)
    ppo.add_argument("--checkpoint", required=True)
    ppo.add_argument("--steps", type=int, default=100000)
    ppo.add_argument("--rollout-steps", type=int, default=1024)
    ppo.add_argument("--output", default="bendersetal/rl/models/ppo_policy.pt")
    ppo.set_defaults(run=_ppo)

    args = parser.parse_args(argv)
    if args.wind_limit < 0:
        parser.error("--wind-limit must be non-negative")
    args.run(args)


if __name__ == "__main__":
    main()
