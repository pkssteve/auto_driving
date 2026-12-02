"""Evaluate the trained steering on fresh 12-second synthetic routes."""

import argparse
from pathlib import Path
import runpy

import numpy as np
from stable_baselines3 import PPO
import torch

from avlab.metrics import write_json


def curvature(profile, severity, transition, time_s):
    if profile == "arc":
        return severity
    if profile == "s-bend":
        return severity * np.tanh((transition - time_s) / 2.0)
    if profile == "straight-to-curve":
        return severity * np.clip((time_s - transition) / 2.0, 0, 1)
    return np.zeros_like(severity)


def measure(policy, dynamics, profile, repetitions, seed):
    horizon = 240
    env = dynamics(repetitions, seed, period=7, evaluation=True, horizon=horizon)
    env.side.fill(0)
    turns = np.random.default_rng(seed + 7).choice([-1, 1], env.num_envs)
    random = np.random.default_rng(seed + 8)
    severity = random.uniform(.004, .012, repetitions) * turns
    transition = random.uniform(3.5, 7.5, repetitions)
    env.reset()
    env.curvature[:] = curvature(profile, severity, transition, 0.0)
    obs = env._observe()
    peak = np.zeros(repetitions)
    departed = np.zeros(repetitions, dtype=bool)
    samples = []
    for tick in range(horizon):
        env.curvature[:] = curvature(profile, severity, transition, (tick + 1) * .05)
        commands = policy.get_distribution(torch.from_numpy(obs)).distribution.mean.numpy()
        obs, _, done, info = env.step(commands)
        lateral = np.abs(env.lateral)
        for index in np.flatnonzero(done):
            lateral[index] = abs(info[index]["terminal_lateral_m"])
            departed[index] |= not info[index]["TimeLimit.truncated"]
        lateral[departed] = np.maximum(lateral[departed], 1.84)
        peak = np.maximum(peak, lateral)
        samples.append(lateral)
    env.close()
    return {"count": repetitions, "departures": int(departed.sum()),
            "center_band_all_ticks": int(((peak <= .30) & ~departed).sum()),
            "median_peak_error_m": float(np.median(peak)), "p95_peak_error_m": float(np.percentile(peak, 95)),
            "centered_fraction": float(np.mean(np.stack(samples) <= .30))}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    training = runpy.run_path("scripts/train-lane-ppo.py")
    model = PPO.load(args.ppo, device="cpu", custom_objects={"policy_class": training["BoundedSteering"]})
    profiles = ["straight", "arc", "s-bend", "straight-to-curve"]
    results = {profile: measure(model.policy, training["LaneDynamics"], profile, 256, 12601 + index * 250)
               for index, profile in enumerate(profiles)}
    write_json(args.output, {"simulation": "kinematic", "horizon_s": 12, "training_steps": model.num_timesteps,
                             "profiles": results})
    print(results, flush=True)


if __name__ == "__main__":
    main()
