"""Train a fixed-path follower with DAgger/BC and PPO."""
import argparse
from pathlib import Path

import torch


def _resolve_device(requested: str) -> str:
    """Resolve a device string, auto-detecting CUDA when requested."""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but not available. "
            "Check that NVIDIA drivers are installed and torch was "
            "built with CUDA support."
        )
    return requested


from .env import FixedPathEnv
from .policy import ActorCritic, PolicyConfig, load_policy, save_policy
from .training import PPOConfig, build_default_paths, train_dagger, train_ppo


def _paths(args):
    return build_default_paths(
        (args.plan_wind_n, args.plan_wind_e),
        num_random=getattr(args, "num_random_paths", 8),
        seed=args.seed,
    )


def _dagger(args):
    device = _resolve_device(args.device)
    if args.verbose and device == "cuda":
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    torch.manual_seed(args.seed)
    plan_wind = (args.plan_wind_n, args.plan_wind_e)
    paths = _paths(args)
    if args.verbose:
        print(f"Built fallback pool: {len(paths)} paths")
    policy = ActorCritic(PolicyConfig()).to(device)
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
            plan_wind=plan_wind,
            forecast_limit=args.forecast_limit,
            drift_magnitude=args.drift_magnitude,
            seed=args.seed,
            dataset_path=args.dataset_path,
            resume_dataset=args.resume_dataset,
            verbose=args.verbose,
        )
    finally:
        expert_env.close()
        learner_env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_policy(policy, output, {"stage": "dagger_bc", "history": history})
    print(f"Saved DAgger/BC policy: {output}")
    if history["dagger_episodes"]:
        print(f"Aggregated demonstrations: "
              f"{history['dagger_episodes'][-1]['dataset_size']}")
    else:
        print("Initial BC only (no DAgger iterations)")


def _ppo(args):
    device = _resolve_device(args.device)
    if args.verbose and device == "cuda":
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    plan_wind = (args.plan_wind_n, args.plan_wind_e)
    paths = _paths(args)
    if args.verbose:
        print(f"Built fallback pool: {len(paths)} paths")
    policy, metadata = load_policy(args.checkpoint, device=device)
    env = FixedPathEnv(paths[0], controller="policy")

    # Load reference policy for KL penalty (frozen copy of the BC checkpoint).
    reference_policy = None
    if args.kl_coef > 0.0:
        reference_policy, _ = load_policy(args.checkpoint, device=device)
        if args.verbose:
            print(f"Loaded reference policy for KL penalty "
                  f"(kl_coef={args.kl_coef})")

    def _checkpoint_cb(pol, state):
        cp = Path(args.output).with_suffix(".checkpoint.pt")
        save_policy(pol, cp, {**metadata, **state})

    try:
        history = train_ppo(
            policy, env, paths, total_steps=args.steps,
            config=PPOConfig(rollout_steps=args.rollout_steps,
                             target_kl=(args.target_kl
                                        if args.target_kl > 0.0 else None),
                             kl_coef=args.kl_coef),
            plan_wind=plan_wind,
            forecast_limit=args.forecast_limit,
            drift_magnitude=args.drift_magnitude,
            seed=args.seed,
            checkpoint_callback=_checkpoint_cb if args.checkpoint_every else None,
            verbose=args.verbose,
            reference_policy=reference_policy,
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


def main(argv=None):
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def _add_common(parser):
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--plan-wind-n", type=float, default=0.0)
        parser.add_argument("--plan-wind-e", type=float, default=0.0)
        parser.add_argument("--forecast-limit", type=float, default=5.0,
                            help="max wind offset from path forecast [m/s]")
        parser.add_argument("--drift-magnitude", type=float, default=2.0,
                            help="max per-event wind drift delta [m/s]")
        parser.add_argument("--num-random-paths", type=int, default=8,
                            help="number of random 3D paths in fallback pool")
        parser.add_argument("--device", default="auto",
                            choices=["auto", "cpu", "cuda"],
                            help="compute device (default: auto-detect)")
        parser.add_argument("--verbose", "-v", action="store_true",
                            help="print per-episode path corners and progress")

    dagger = commands.add_parser(
        "dagger", help="collect expert labels and train a BC policy")
    _add_common(dagger)
    dagger.add_argument("--initial-episodes", type=int, default=5)
    dagger.add_argument("--iterations", type=int, default=5)
    dagger.add_argument("--episodes-per-iteration", type=int, default=2)
    dagger.add_argument("--bc-epochs", type=int, default=10)
    dagger.add_argument("--output", default="rl/models/dagger_policy.pt")
    dagger.add_argument("--dataset-path", default=None,
                        help="save/update aggregated dataset .npz here")
    dagger.add_argument("--resume-dataset", default=None,
                        help="resume from an existing dataset .npz")
    dagger.set_defaults(run=_dagger)

    ppo = commands.add_parser(
        "ppo", help="fine-tune a DAgger/BC checkpoint with PPO")
    _add_common(ppo)
    ppo.add_argument("--checkpoint", default="rl/models/dagger_policy.pt")
    ppo.add_argument("--steps", type=int, default=100000)
    ppo.add_argument("--rollout-steps", type=int, default=1024)
    ppo.add_argument("--target-kl", type=float, default=0.02,
                     help="trust-region KL guard; stop update epochs when mean "
                     "approx KL exceeds this (<=0 disables early stopping)")
    ppo.add_argument("--kl-coef", type=float, default=0.0,
                     help="KL-divergence penalty coefficient (RLHF-style); "
                     "anchors fine-tuning to the BC reference policy "
                     "(0.0 disables, default)")
    ppo.add_argument("--output", default="rl/models/ppo_policy.pt")
    ppo.add_argument("--checkpoint-every", action="store_true",
                     help="save a checkpoint after each PPO update")
    ppo.set_defaults(run=_ppo)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
