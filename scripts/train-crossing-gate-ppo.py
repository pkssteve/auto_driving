"""Refine a learned crossing brake gate with PPO in longitudinal scene replay."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
from typing import NamedTuple

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver
from avlab.voxel_lane import attenuate_lane_markings


class Track(NamedTuple):
    hidden: np.ndarray
    raw: np.ndarray
    offsets: np.ndarray
    strength: np.ndarray
    reference: np.ndarray
    speed: np.ndarray
    gap: np.ndarray
    occupied: np.ndarray
    release: np.ndarray
    dt: float
    weight: float
    clear_lane: bool = False
    protected: np.ndarray | None = None


class CrossingGateReplay(gym.Env):
    """Replay perception while signed pedal changes affect speed and forward clearance."""

    def __init__(self, tracks, *, clear_lane_cost=0., protected_hazard_cost=0.):
        self.tracks = tracks
        self.clear_lane_cost = clear_lane_cost
        self.protected_hazard_cost = protected_hazard_cost
        self.sampling = np.asarray([track.weight for track in tracks], dtype=np.float64)
        self.sampling /= self.sampling.sum()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (tracks[0].hidden.shape[1],), dtype=np.float32)
        self.action_space = gym.spaces.Box(-12., 12., (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = self.np_random.choice(len(self.tracks), p=self.sampling)
        self.active = self.tracks[index]
        self.tick = 0
        self.speed_error = 0.
        self.distance_error = 0.
        self.pedal_delta = 0.
        self.response = self.np_random.uniform(4., 6.)
        return self.active.hidden[0].copy(), {}

    def step(self, action):
        track, index = self.active, self.tick
        confidence = np.clip((float(action[0]) + 3.) / 6., 0., 1.)
        correction = track.offsets[index] - confidence * track.strength[index]
        demand = np.tanh(track.raw[index, 0] + correction) - np.tanh(track.raw[index, 1] - correction)
        signed = float(np.sign(demand) * min(1., max(0., abs(demand) - .05)))
        difference = signed - track.reference[index]
        self.speed_error += track.dt * (self.response * difference - .45 * self.speed_error)
        self.speed_error = max(-track.speed[index], self.speed_error)
        speed = track.speed[index] + self.speed_error
        self.distance_error += track.dt * self.speed_error
        ahead = track.gap[index] - self.distance_error
        reward = -1.5 * difference**2 - .65 * (difference - self.pedal_delta)**2
        if track.occupied[index]:
            reward -= 7.5 * max(0., signed - .02)
            closing = max(0., speed - np.sqrt(1.4 * max(0., ahead - 3.)))
            reward -= .35 * closing**2
        else:
            reward -= 2.25 * max(0., -difference)
        if track.release[index]:
            reward -= 2.7 * max(0., track.reference[index] - signed)
            reward -= .30 * max(0., -self.speed_error)
        if self.clear_lane_cost and track.clear_lane:
            reward -= self.clear_lane_cost * max(0., -signed - .05) * float(speed < 5.8)
            reward -= .25 * max(0., speed - 5.8)**2
        if self.protected_hazard_cost and track.protected is not None and track.protected[index]:
            reward -= self.protected_hazard_cost * max(0., difference)
        self.pedal_delta = difference
        self.tick += 1
        completed = self.tick == len(track.hidden)
        return track.hidden[min(self.tick, len(track.hidden) - 1)].copy(), float(reward), False, completed, {}


@torch.inference_mode()
def hidden_tracks(scene, input_features, model, scene_maps):
    branch = model.policy.crossing_lane
    maps = scene_maps(scene)
    inputs = torch.from_numpy(input_features)
    encoded = branch.encoder(maps)
    state = branch.response[1](branch.response[0](torch.cat((encoded, inputs), dim=1)))
    magnitude = 1.8 * branch.response[-1](state)[:, 1].sigmoid()
    offsets = model.policy.pedal_recovery(inputs).flatten()
    return state.numpy(), offsets.numpy(), magnitude.numpy()


def windows(sample):
    kind, telemetry, _ = sample
    occupied = (telemetry['gap'] > 0.) & (abs(telemetry['lateral']) <= 1.5)
    release = np.zeros_like(occupied)
    if kind == 'pedestrian' and occupied.any():
        finish = np.flatnonzero(occupied)[-1] + 1
        release[finish:finish + round(1.2 / float(telemetry['dt_s']))] = True
    elif kind != 'pedestrian':
        occupied[:] = False
    return occupied, release


def protected_windows(sample):
    kind, telemetry, _ = sample
    if kind == 'pedestrian':
        return windows(sample)[0]
    ahead = (telemetry['gap'] > 0.) & (abs(telemetry['lateral']) <= 1.5)
    if kind == 'obstacle':
        return ahead & (telemetry['gap'] <= 13.3)
    if kind == 'lead':
        closing = telemetry['measured_speed_mps'] - telemetry['actor_speed']
        return ahead & (telemetry['gap'] < 9.5) & (closing > .1)
    return np.zeros_like(ahead)


@torch.no_grad()
def projected_initial_gate(head, tracks, *, protect=False):
    """Refit saturated logits near their active boundary before PPO exploration."""
    hidden = torch.from_numpy(np.concatenate([track.hidden for track in tracks])).double()
    weight = head.weight[0].double()
    bias = head.bias[0].double()
    scores = hidden @ weight + bias
    target = scores.clamp(-2.95, 2.95)
    design = torch.cat((hidden, torch.ones((len(hidden), 1), dtype=hidden.dtype)), dim=1)
    weighted = design
    if protect:
        hazard = torch.from_numpy(np.concatenate([track.protected for track in tracks]))
        target = torch.where(hazard, scores.clamp(-3., 4.5), target)
        weighted = design * torch.where(hazard, 4., 1.)[:, None]
    gram = design.T @ weighted
    ridge = .0001 * torch.diag(gram).mean() * torch.eye(gram.shape[0], dtype=gram.dtype)
    coefficients = torch.linalg.solve(gram + ridge, weighted.T @ target)
    estimate = design @ coefficients
    confidence_delta = (estimate.clamp(-3., 3.) - scores.clamp(-3., 3.)).abs() / 6.
    summary = {"training_ticks": len(hidden), "mean_absolute_confidence_change": float(confidence_delta.mean()),
               "maximum_absolute_confidence_change": float(confidence_delta.max())}
    return coefficients[:-1].reshape(1, -1), coefficients[-1:], summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','dataset','output'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--clear-lane-cost',type=float,default=0.,
                        help='Cost of unnecessary brake below 5.8 m/s on clear lane training recordings.')
    parser.add_argument('--exploration-log-std',type=float,default=-1.25,
                        help='Initial log standard deviation of the PPO brake-gate action.')
    parser.add_argument('--project-initial-gate', action='store_true',
                        help='Fit an initialization on clipped logits so PPO can explore saturated gate states.')
    parser.add_argument('--protected-hazard-cost',type=float,default=0.,
                        help='Cost of weakening baseline braking at a confirmed hazard in the training recordings.')
    parser.add_argument('--augment-faint-paint', action='store_true',
                        help='Add 15%% reconstructed paint variants for designated training recordings.')
    if (args := parser.parse_args()).rounds < 1:
        parser.error('Choose at least one PPO round.')
    if not np.isfinite(args.clear_lane_cost) or args.clear_lane_cost < 0.:
        parser.error('The clear-lane cost must be finite and nonnegative.')
    if not -5. <= args.exploration_log_std <= 2.:
        parser.error('The initial exploration log standard deviation must be between -5 and 2.')
    if not np.isfinite(args.protected_hazard_cost) or args.protected_hazard_cost < 0.:
        parser.error('The protected-hazard cost must be finite and nonnegative.')
    torch.set_num_threads(1)
    torch.manual_seed(32913)
    scripts=Path(__file__).parent
    tape=runpy.run_path(str(scripts/'train-pedal-recovery.py'))
    crossing=runpy.run_path(str(scripts/'train-crossing-response.py'))
    scene_maps=runpy.run_path(str(scripts/'train-crossing-lane.py'))['scene_maps']
    metrics=runpy.run_path(str(scripts/'rebalance-pedal-recovery.py'))['measure']
    report_clip=runpy.run_path(str(scripts/'train-crossing-stop-pedals.py'))['report_clip']
    model=SemanticDriver(args.checkpoint,'cpu')
    branch=model.policy.crossing_lane
    if branch is None:
        parser.error('Provide a fitted lane-aware crossing checkpoint.')
    specs=json.loads(args.dataset.read_text())
    tracks, scenes, original = [], {}, {}
    augmented_tracks = 0
    for name, case in specs.items():
        sample=tape['prepare'](case, model)
        recovery,raw,actions=tape['replay'](model,sample)
        scenes[name],original[name]=sample,actions
        if case['split']!='train':
            continue
        duration=sample[1]['dt_s']
        state,offsets,strength=hidden_tracks(sample,recovery,model,scene_maps)
        tracks.append(Track(state,raw,offsets,strength,actions[:,1]-actions[:,2],sample[1]['measured_speed_mps'],
                            sample[1]['gap'],*windows(sample),float(duration),float(case.get('weight',1.)),
                            sample[0] == 'lane',protected_windows(sample)))
        if args.augment_faint_paint and case.get('augment_faint_paint'):
            kind, telemetry, frames = sample
            faded = {tick: replace(frame, semantics=attenuate_lane_markings(frame.semantics, .15))
                     for tick, frame in frames.items()}
            variant = kind, telemetry, faded
            recovery, raw, actions = tape['replay'](model, variant)
            state, offsets, strength = hidden_tracks(variant, recovery, model, scene_maps)
            # Preserve the brake response from the original view of the confirmed hazard.
            reference = tracks[-1].reference if kind != 'lane' else actions[:, 1] - actions[:, 2]
            tracks.append(tracks[-1]._replace(hidden=state, raw=raw, offsets=offsets, strength=strength,
                                               reference=reference, weight=tracks[-1].weight * .7))
            augmented_tracks += 1
    if not tracks or not any(track.occupied.any() for track in tracks):
        parser.error('Provide at least one observed lane-occupying crossing.')
    if any(not np.isfinite(track.weight) or track.weight<=0 for track in tracks):
        parser.error('Supply positive finite sampling weights.')
    if args.clear_lane_cost and not any(track.clear_lane for track in tracks):
        parser.error('A clear-lane cost requires clear lane training recordings.')

    env=DummyVecEnv([lambda:CrossingGateReplay(tracks, clear_lane_cost=args.clear_lane_cost,
                                              protected_hazard_cost=args.protected_hazard_cost) for _ in range(8)])
    agent=PPO('MlpPolicy',env,seed=32913,device='cpu',n_steps=128,batch_size=256,n_epochs=5,
              learning_rate=.00020,gamma=.98,target_kl=.02,
              policy_kwargs={'net_arch':{'pi':[],'vf':[48,32]},'log_std_init':args.exploration_log_std})
    head=branch.response[-1]
    initial_projection = None
    with torch.no_grad():
        weight, bias = head.weight[:1], head.bias[:1]
        if args.project_initial_gate:
            weight, bias, initial_projection = projected_initial_gate(head, tracks, protect=bool(args.protected_hazard_cost))
        agent.policy.action_net.weight.copy_(weight)
        agent.policy.action_net.bias.copy_(bias)
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    args.output.mkdir(parents=True,exist_ok=False)

    def score(name, actions):
        sample=scenes[name]
        result=crossing['metrics'](sample,original[name],actions,report_clip,metrics)
        occupied,_=windows(sample)
        signed=actions[:,1]-actions[:,2]
        adjacent=occupied[1:] & occupied[:-1]
        result['occupied_mean_change']=float(abs(np.diff(signed)[adjacent]).mean()) if adjacent.any() else None
        if sample[0] == 'lane':
            speed = sample[1]['measured_speed_mps']
            result['clear_below_5_8_brake_ticks'] = int(((speed < 5.8) & (actions[:, 2] > .05)).sum())
            result['stopped_brake_ticks'] = int(((speed < .25) & (actions[:, 2] > .05)).sum())
        return result

    results={'baseline':{name:score(name,actions) for name,actions in original.items()},'rounds':[],
             'clear_lane_cost': args.clear_lane_cost, 'train_clear_lanes': sum(track.clear_lane for track in tracks),
             'exploration_log_std': args.exploration_log_std, 'initial_projection': initial_projection,
             'protected_hazard_cost': args.protected_hazard_cost, 'augmented_faint_paint_tracks': augmented_tracks}
    try:
        for _ in range(args.rounds):
            agent.learn(12288,reset_num_timesteps=False)
            with torch.no_grad():
                head.weight[:1].copy_(agent.policy.action_net.weight)
                head.bias[:1].copy_(agent.policy.action_net.bias)
            name=f'round-{agent.num_timesteps}.pt'
            payload['policy']=model.policy.state_dict()
            torch.save(payload,args.output/name)
            measured={key:score(key,tape['replay'](model,sample)[-1]) for key,sample in scenes.items()}
            results['rounds'].append({'file':name,'steps':agent.num_timesteps,'cases':measured})
            write_json(args.output/'training.json',results)
            print(name,{key:(row['occupied_positive_ticks'],row.get('release_delay_s'))
                        for key,row in measured.items() if specs[key]['split']!='train'},flush=True)
    finally:
        env.close()


if __name__=='__main__':
    main()
