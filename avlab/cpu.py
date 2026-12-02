import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from avlab.metadrive_env import make_env
from avlab.metrics import metadrive_outcome, summarize, write_json


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    env = make_env(args.seed, args.maps, args.traffic, args.horizon, args.blocks)
    config = vars(args).copy()
    config.pop("func")
    config["output"] = str(args.output)
    config["resume"] = str(args.resume) if args.resume else None
    write_json(args.output / "training.json", config)
    try:
        model = (
            PPO.load(args.resume, env=env, device="cpu")
            if args.resume
            else PPO(
                "MlpPolicy", env, verbose=1, device="cpu", seed=args.seed,
                n_steps=1024, batch_size=128, learning_rate=3e-4,
            )
        )
        callback = CheckpointCallback(
            save_freq=10240, save_path=args.output / "checkpoints", name_prefix="ppo",
        )
        model.learn(
            total_timesteps=args.steps, callback=callback, reset_num_timesteps=args.resume is None,
        )
        model.save(args.output / "ppo")
        print(f"Saved {args.output / 'ppo.zip'} at {model.num_timesteps} environment steps.")
    finally:
        env.close()


def evaluate(args):
    model = PPO.load(args.model, device="cpu") if args.model else None
    env = make_env(args.seed, args.episodes, args.traffic, args.horizon, args.blocks, args.policy == "idm")
    episodes = []
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            reward_sum = 0.0
            for step in range(1, args.horizon + 2):
                if model is not None:
                    action, _ = model.predict(obs, deterministic=True)
                elif args.policy == "idm":
                    action = np.zeros(2, dtype=np.float32)
                else:
                    action = rng.uniform(-1, 1, size=2).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                reward_sum += float(reward)
                if terminated or truncated:
                    break
            outcome = metadrive_outcome(info)
            episode = {
                "seed": seed, "outcome": outcome, "success": outcome == "success",
                "completion": float(np.clip(info["route_completion"], 0, 1)),
                "steps": step, "reward": reward_sum,
            }
            episodes.append(episode)
            print(episode, flush=True)
    finally:
        env.close()
    report = {
        "simulator": "MetaDrive 0.4.3", "policy": args.policy, "model": args.model,
        "traffic_density": args.traffic, "map_blocks": args.blocks,
        "horizon": args.horizon, "summary": summarize(episodes), "results": episodes,
    }
    write_json(args.output, report)
    print(report["summary"])


def main():
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description="MetaDrive headless state-policy experiments")
    commands = cli.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--steps", type=int, default=51200)
    train_parser.add_argument("--maps", type=int, default=30)
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.set_defaults(func=train)
    eval_parser = commands.add_parser("eval")
    eval_parser.add_argument("--policy", choices=("ppo", "idm", "random"), required=True)
    eval_parser.add_argument("--episodes", type=int, default=20)
    eval_parser.add_argument("--model")
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.set_defaults(func=evaluate)
    for parser, seed in ((train_parser, 1000), (eval_parser, 2000)):
        parser.add_argument("--seed", type=int, default=seed)
        parser.add_argument("--traffic", type=float, default=0.12)
        parser.add_argument("--horizon", type=int, default=400)
        parser.add_argument("--blocks", type=int, default=3)
    args = cli.parse_args()
    for name in ("horizon", "blocks", "episodes", "steps", "maps"):
        if hasattr(args, name) and getattr(args, name) < 1:
            cli.error(f"--{name} must be positive.")
    if not 0 <= args.traffic <= 1:
        cli.error("--traffic must be between 0 and 1.")
    if args.command == "eval" and bool(args.model) != (args.policy == "ppo"):
        cli.error("--model is required for PPO and is only used for PPO.")
    args.func(args)


if __name__ == "__main__":
    main()
