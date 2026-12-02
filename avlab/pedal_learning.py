import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from avlab.carla_env import SCENARIOS


def imitate_pedals(model, env, episodes, epochs, seed):
    """Initialize the three-action PPO actor using its simulator teacher."""
    original_scenario = env.scenario
    scenarios = SCENARIOS if original_scenario == "mixed" else (original_scenario,)
    rng = np.random.default_rng(seed)
    observations, targets, successful = [], [], 0
    try:
        for index, scenario in enumerate(scenarios):
            env.scenario = scenario
            for episode in range(episodes):
                obs, _ = env.reset(seed=seed + index * 1000 + episode)
                for _ in range(env.horizon):
                    teacher = env.teacher_action()
                    observations.append(obs)
                    targets.append(teacher)
                    applied = teacher.copy()
                    # Sample small steering errors so the teacher also labels recovery states.
                    applied[0] += rng.normal(0.0, 0.025)
                    obs, _, terminated, truncated, info = env.step(applied)
                    if terminated or truncated:
                        successful += int(info["success"])
                        break
            print(f"Teacher demonstrations: {scenario}, {episodes} episodes", flush=True)
    finally:
        env.scenario = original_scenario

    inputs = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
    expected = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
    # PPO clips raw actions at zero for the pedals. Give a released pedal
    # breathing room so small sampling errors cannot unintentionally press it.
    exposed = expected.clone()
    exposed[:, 1:] = torch.where(expected[:, 1:] == 0, -0.12, expected[:, 1:])
    batches = DataLoader(TensorDataset(inputs, exposed), batch_size=256, shuffle=True)
    optimizer = torch.optim.AdamW(model.policy.parameters(), lr=1e-3)
    weights = torch.tensor([10.0, 1.0, 2.0])
    for _ in range(epochs):
        total = 0.0
        for states, commands in batches:
            mean = model.policy.get_distribution(states).distribution.mean
            error = F.smooth_l1_loss(mean, commands, reduction="none")
            loss = (error * weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(states)
    return {"teacher_episodes": episodes * len(scenarios), "teacher_successes": successful,
            "teacher_frames": len(inputs), "epochs": epochs, "final_weighted_loss": total / len(inputs)}
