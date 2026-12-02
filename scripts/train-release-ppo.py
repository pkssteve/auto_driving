"""Train an after-crossing pedal residual with PPO on recorded 3D observations."""

import argparse
import json
from pathlib import Path
import runpy

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from avlab.metrics import write_json
from avlab.semantic_world import PEDAL_RECOVERY_REPAIR, PedalRecoveryBlend, SemanticDriver


class ReleaseReplay(gym.Env):
    """Replay scene features and let pedal changes affect a longitudinal speed surrogate."""

    def __init__(self, tracks):
        self.tracks = tracks
        width = tracks[0][0].shape[1]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-2., 2., (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.track = self.tracks[self.np_random.integers(len(self.tracks))]
        self.tick = 0
        self.speed_offset = 0.
        self.actuator_gain = self.np_random.uniform(4.0, 6.0)
        self.started = False
        return self.track[0][0].copy(), {}

    def step(self, action):
        features, raw, blend, recorded, dt, speed, release, occupied = self.track
        tick = self.tick
        correction = float(np.clip(action[0], 0., .35)) + blend[tick]
        demand = np.tanh(raw[tick, 0] + correction) - np.tanh(raw[tick, 1] - correction)
        signed = float(np.sign(demand) * max(0., abs(demand) - .05))
        difference = signed - recorded[tick]
        self.speed_offset += dt * (self.actuator_gain * difference - .45 * self.speed_offset)
        self.speed_offset = max(-speed[tick], self.speed_offset)
        reward = -2.0 * difference**2
        if release[tick]:
            self.started |= signed > .05
            useful_speed = np.clip(2.4 - speed[tick], 0., 1.)
            reward += .55 * signed * useful_speed + .4 * self.speed_offset
            if not self.started:
                reward -= .65
        else:
            reward -= 1.7 * max(0., difference)
        if occupied[tick]:
            reward -= 14. * max(0., signed - max(.025, recorded[tick]))
        self.tick += 1
        finished = self.tick == len(features)
        return features[min(self.tick, len(features) - 1)].copy(), float(reward), False, finished, {}


def windows(kind, data):
    gap, lateral = data['gap'], data['lateral']
    occupied = (gap > 0.) & (abs(lateral) <= 1.5)
    clear = np.zeros_like(occupied)
    if kind == 'pedestrian' and occupied.any():
        last = np.flatnonzero(occupied)[-1]
        window = max(1, round(1.25 / float(data['dt_s'])))
        clear[last + 1:last + 1 + window] = True
    return clear, occupied


def release_metrics(sample, baseline, actions, measure):
    _, data, _ = sample
    clear, _ = windows(*sample[:2])
    row = measure(sample, baseline, actions)
    positive = np.flatnonzero(actions[clear, 1] > .05)
    row['first_accelerator_after_clear_s'] = float(positive[0] * data['dt_s']) if positive.size else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'dataset', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('Choose a positive number of PPO rounds.')
    torch.set_num_threads(1)
    torch.manual_seed(86031)
    source = Path(__file__).parent
    tape = runpy.run_path(str(source / 'train-pedal-recovery.py'))
    crossing = runpy.run_path(str(source / 'train-crossing-stop-pedals.py'))['report_clip']
    metrics = runpy.run_path(str(source / 'rebalance-pedal-recovery.py'))['measure']
    driver = SemanticDriver(args.checkpoint, 'cpu')
    blend = driver.policy.pedal_recovery
    if not isinstance(blend, PedalRecoveryBlend) or blend.repair is not None:
        parser.error('Provide the pedal blend checkpoint before addition of a repair head.')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cases = json.loads(args.dataset.read_text())
    samples, baseline, tracks = {}, {}, []
    for name, case in cases.items():
        sample = tape['prepare'](case, driver)
        features, raw, recorded = tape['replay'](driver, sample)
        samples[name], baseline[name] = sample, recorded
        if case['split'] == 'train':
            with torch.inference_mode():
                offsets = blend(torch.from_numpy(features)).flatten().numpy()
            data = sample[1]
            tracks.append((features, raw, offsets, recorded[:, 1] - recorded[:, 2], float(data['dt_s']),
                           data['measured_speed_mps'], *windows(*sample[:2])))
    if not tracks or not any(track[6].any() for track in tracks):
        parser.error('Include at least one training recording with a completed crossing.')

    def score(sample, before, actions):
        return release_metrics(sample, before, actions, lambda *rows: crossing(*rows, metrics))

    blend.repair = blend.repair_network(blend.weights[0].in_features).eval()
    with torch.no_grad():
        blend.repair[-1].weight.mul_(.1)
        blend.repair[-1].bias.fill_(-.04)
    env = DummyVecEnv([lambda: ReleaseReplay(tracks) for _ in range(8)])
    agent = PPO('MlpPolicy', env, seed=86031, device='cpu', n_steps=128, batch_size=256, n_epochs=4,
                learning_rate=.00065, gamma=.98, target_kl=.035,
                policy_kwargs={'net_arch': {'pi': [32], 'vf': [48, 32]}, 'activation_fn': torch.nn.SiLU,
                               'log_std_init': -2.5})
    first = agent.policy.mlp_extractor.policy_net[0]
    output = agent.policy.action_net
    first.load_state_dict(blend.repair[0].state_dict())
    output.load_state_dict(blend.repair[-1].state_dict())
    args.output.mkdir(parents=True, exist_ok=False)
    payload['pedal_recovery_context'] = PEDAL_RECOVERY_REPAIR
    old = {name: score(sample, baseline[name], baseline[name]) for name, sample in samples.items()}
    report = {'baseline': old, 'training_episodes': len(tracks), 'rounds': []}
    for _ in range(args.rounds):
        agent.learn(12288, reset_num_timesteps=False)
        blend.repair[0].load_state_dict(first.state_dict())
        blend.repair[-1].load_state_dict(output.state_dict())
        filename = f'round-{agent.num_timesteps}.pt'
        payload['policy'] = driver.policy.state_dict()
        torch.save(payload, args.output / filename)
        results = {name: score(sample, baseline[name], tape['replay'](driver, sample)[2])
                   for name, sample in samples.items()}
        report['rounds'].append({'file': filename, 'steps': agent.num_timesteps, 'results': results})
        write_json(args.output / 'training.json', report)
        print(filename, {name: (row['first_accelerator_after_clear_s'], row['occupied_positive_ticks'])
                         for name, row in results.items() if cases[name]['split'] != 'train'}, flush=True)
    env.close()


if __name__ == '__main__':
    main()
