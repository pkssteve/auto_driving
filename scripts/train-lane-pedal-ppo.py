"""Tune only the pedal output layer with PPO on cached camera observations."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv
import torch
from torch import nn
from torch.nn import functional as F

from avlab.lane_steering import LANE_CONTROL_HIDDEN
from avlab.longitudinal import REGEN_DECEL_MPS2
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import PEDAL_SPEED_CONTEXT, SemanticDriver
from avlab.voxel_lane import attenuate_lane_markings


DT = .05
HORIZON = 120
TARGET_SPEED = 4.45
PEDAL_DEADBAND = .05
FRICTION_BRAKE_GAIN = 15.
PRETRAIN_HORIZON_S = .85
DEFAULT_DYNAMICS = {
    "accelerator_gain": (4.7, 6.8), "rolling_drag": (.65, 1.10), "speed_drag": (.04, .10),
    "friction_gain": (FRICTION_BRAKE_GAIN, FRICTION_BRAKE_GAIN), "actuator_response": (1., 1.),
}


def read_dynamics(path):
    ranges = json.loads(path.read_text())
    if not isinstance(ranges, dict) or ranges.keys() != DEFAULT_DYNAMICS.keys():
        raise ValueError(f"{path} must supply ranges for {', '.join(DEFAULT_DYNAMICS)}.")
    for name, bounds in ranges.items():
        if (not isinstance(bounds, list) or len(bounds) != 2
                or not all(isinstance(value, (int, float)) and np.isfinite(value) for value in bounds)
                or not 0 <= bounds[0] <= bounds[1]):
            raise ValueError(f"Invalid nonnegative range for {name} in {path}.")
    if not 0. < ranges["actuator_response"][0] <= ranges["actuator_response"][1] <= 1.:
        raise ValueError("Actuator response must be above zero and at most one.")
    return ranges


def read_hazards(path):
    """Load simulator labels at camera exposures, never features for the policy."""
    with np.load(path, allow_pickle=False) as data:
        ticks = data["ticks"]
        gap = data["hazard_gap_m"]
        actor_speed = data["hazard_speed_mps"]
        pedestrian = data["pedestrian_occupied"]
        if (ticks.ndim != 1 or len(ticks) < 2 or not np.issubdtype(ticks.dtype, np.integer)
                or ticks[0] != 0 or ticks[1] <= 0 or (np.diff(ticks) != ticks[1]).any()
                or not np.isclose(float(data["dt_s"]), DT, rtol=0., atol=1e-8)):
            raise ValueError(f"Expected regularly spaced camera exposures on {DT}s ticks in {path}.")
        velocity = data.get("measured_speed_mps")
        if velocity is None:
            velocity = data["speed"] * MAX_SPEED
        if (velocity.ndim != 1 or len(velocity) <= ticks[-1]
                or any(column.shape != ticks.shape for column in (gap, actor_speed, pedestrian))
                or np.isnan(gap).any() or (gap < 0).any()
                or not np.isfinite(actor_speed).all() or (actor_speed < 0).any()
                or not np.isfinite(velocity).all() or (velocity < 0).any()
                or not np.isin(pedestrian, (False, True)).all()
                or (pedestrian.astype(bool) & ~np.isfinite(gap)).any()):
            raise ValueError(f"Invalid hazard labels or vehicle speeds in {path}.")
        stride = np.full(len(ticks), ticks[1])
        return np.column_stack((gap, actor_speed, pedestrian, velocity[ticks], stride)).astype(np.float32)


@torch.inference_mode()
def materialize(driver, path, hidden, *, anchors, marking_strength=1.):
    driver.reset()
    rows = []
    with np.load(path, allow_pickle=False) as data:
        images = dict(zip(data["ticks"], data["rgb"], strict=True))
        speeds = data["speed"]
        measured_speeds = data.get("measured_speed_mps", [None] * len(speeds))
        angles = data.get("steering_angle_deg", np.zeros_like(speeds))
        regeneration = data.get("regenerative_decel_mps2", np.zeros_like(speeds))
        for tick, (navigation_speed, actual_speed, angle, regen) in enumerate(
                zip(speeds, measured_speeds, angles, regeneration, strict=True)):
            speed = driver.observed_speed(navigation_speed, actual_speed)
            measured = {"steering_angle_deg": float(angle), "regenerative_decel_mps2": float(regen)}
            if tick in images:
                geometry, semantics = driver.observe(images[tick], float(speed), time_s=tick * float(data["dt_s"]))
                semantics = attenuate_lane_markings(semantics, marking_strength)
                first = driver.policy.head[0]
                if anchors:
                    inputs = driver.policy_features(geometry, semantics, float(speed), **measured)
                    rows.append(F.silu(first(inputs)[0, :hidden]).numpy())
                else:
                    history = driver.brake_history.clone()
                    driver.brake_history.zero_()
                    zero = first(driver.policy_features(geometry, semantics, 0.0, **measured))[0, :hidden]
                    unit = first(driver.policy_features(geometry, semantics, 1.0, **measured))[0, :hidden]
                    driver.brake_history.copy_(history)
                    rows.append(torch.stack((zero, unit - zero)).numpy())
            driver.control(geometry, semantics, float(speed), **measured)
    return np.asarray(rows, dtype=np.float32)


class FrozenPedalMean(nn.Module):
    def __init__(self, weight, bias, basis, speed_weight=None, freeze_readout=False, freeze_speed=False):
        super().__init__()
        self.register_buffer("basis", basis)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.update = nn.Linear(basis.shape[1], 2, bias=False)
        nn.init.zeros_(self.update.weight)
        self.update.requires_grad_(not freeze_readout)
        self.speed_response = nn.Linear(1, 2, bias=False) if speed_weight is not None else None
        if self.speed_response is not None:
            with torch.no_grad():
                self.speed_response.weight.copy_(speed_weight)
            self.speed_response.requires_grad_(not freeze_speed)

    def forward(self, observations):
        hidden = observations[..., :self.weight.shape[1]]
        augmented = F.pad(hidden, (0, 1), value=1.0)
        logits = F.linear(hidden, self.weight, self.bias) + self.update(augmented @ self.basis)
        if self.speed_response is not None:
            logits = logits + self.speed_response(observations[..., -1:])
        return logits.tanh()


class CachedPedalPolicy(ActorCriticPolicy):
    def __init__(self, *args, base_weight, base_bias, basis, speed_weight=None, freeze_readout=False,
                 freeze_speed=False, **kwargs):
        self.initial_action = base_weight, base_bias, basis, speed_weight, freeze_readout, freeze_speed
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = FrozenPedalMean(*self.initial_action)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class LongitudinalReplay(VecEnv):
    def __init__(self, recordings, seed, count, *, comfort_cost=0., measured_overspeed=False,
                 dynamics_profile=None, target_speed=TARGET_SPEED, excess_cost=.5, friction_cost=.15,
                 overspeed_start_range=(MAX_SPEED + 1., 16.), hazards=None):
        self.rng = np.random.default_rng(seed)
        self.comfort_cost = comfort_cost
        self.measured_overspeed = measured_overspeed
        self.profile = dynamics_profile
        self.target_speed = target_speed
        self.excess_cost = excess_cost
        self.friction_cost = friction_cost
        self.overspeed_start_range = overspeed_start_range
        self.frames = np.concatenate(recordings, axis=0)
        ends = np.cumsum([len(recording) for recording in recordings])
        self.last_frame = np.repeat(ends - 1, [len(recording) for recording in recordings])
        self.episode_frame = np.zeros(count, dtype=int)
        self.speed = np.zeros(count, dtype=np.float32)
        self.ticks = np.zeros(count, dtype=int)
        self.acceleration_gain = np.zeros(count, dtype=np.float32)
        self.drag = np.zeros(count, dtype=np.float32)
        self.speed_drag = np.zeros(count, dtype=np.float32)
        self.acceleration = np.zeros(count, dtype=np.float32)
        self.friction_brake = np.zeros(count, dtype=np.float32)
        self.friction_gain = np.full(count, FRICTION_BRAKE_GAIN, dtype=np.float32)
        self.actuator_response = np.ones(count, dtype=np.float32)
        self.hazards = None if hazards is None else np.concatenate(hazards)
        if self.hazards is not None:
            self.frame_stride = self.hazards[:, 4].astype(int)
            self.empty_frames = np.flatnonzero(self.hazards[:, 3] < 0)
            self.hazard_frames = np.flatnonzero(self.hazards[:, 3] >= 0)
            occupied = np.isfinite(self.hazards[:, 0])
            self.vehicle_frames = np.flatnonzero(occupied & (self.hazards[:, 2] == 0))
            self.crossing_frames = np.flatnonzero(occupied & (self.hazards[:, 2] > 0))
            self.travel_difference = np.zeros(count, dtype=np.float32)
            self.hazard_acceleration = np.zeros(count, dtype=bool)
            self.hazard_proximity = np.zeros(count, dtype=bool)
        width = self.frames.shape[-1] + int(measured_overspeed)
        bounds = gym.spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        super().__init__(count, bounds, gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32))

    def start(self, mask):
        size = int(mask.sum())
        self.speed[mask] = self.rng.uniform(.15, MAX_SPEED + 1, size)
        if self.measured_overspeed:
            fast = self.rng.random(size) < .35
            speed = self.speed[mask]
            speed[fast] = self.rng.uniform(*self.overspeed_start_range, int(fast.sum()))
            self.speed[mask] = speed
        ranges = self.profile or DEFAULT_DYNAMICS
        self.acceleration_gain[mask] = self.rng.uniform(*ranges["accelerator_gain"], size)
        self.drag[mask] = self.rng.uniform(*ranges["rolling_drag"], size)
        self.speed_drag[mask] = self.rng.uniform(*ranges["speed_drag"], size)
        if self.profile is not None:
            self.friction_gain[mask] = self.rng.uniform(*ranges["friction_gain"], size)
            self.actuator_response[mask] = self.rng.uniform(*ranges["actuator_response"], size)
        self.episode_frame[mask] = self.rng.integers(len(self.frames), size=size)
        if self.hazards is not None and len(self.hazard_frames):
            recorded = np.ones(size, dtype=bool) if not len(self.empty_frames) else self.rng.random(size) < .64
            frames = self.episode_frame[mask]
            frames[recorded] = self.rng.choice(self.hazard_frames, size=int(recorded.sum()))
            focus = self.rng.random(size)
            for start, end, pool in ((0., .32, self.vehicle_frames), (.32, .64, self.crossing_frames)):
                if len(pool):
                    sample = recorded & (focus >= start) & (focus < end)
                    frames[sample] = self.rng.choice(pool, size=int(sample.sum()))
            if len(self.empty_frames):
                frames[~recorded] = self.rng.choice(self.empty_frames, size=int((~recorded).sum()))
            self.episode_frame[mask] = frames
            speeds = self.speed[mask]
            speeds[recorded] = (self.hazards[frames[recorded], 3]
                                + self.rng.uniform(-.28, .28, size=int(recorded.sum()))).clip(min=0.)
            self.speed[mask] = speeds
            self.travel_difference[mask] = 0
        self.ticks[mask] = 0
        self.acceleration[mask] = 0
        self.friction_brake[mask] = 0

    def frame_indices(self):
        start = self.episode_frame
        stride = 7 if self.hazards is None else self.frame_stride[start]
        return np.minimum(start + self.ticks // stride, self.last_frame[start])

    def observe(self):
        zero, speed_effect = self.frames[self.frame_indices()].transpose(1, 0, 2)
        speed = self.speed[:, None] / MAX_SPEED
        preactivation = zero + speed_effect * speed.clip(0, 1)
        hidden = preactivation / (1 + np.exp(-preactivation.clip(-60, 60)))
        if self.measured_overspeed:
            hidden = np.concatenate((hidden, (speed - 1.).clip(min=0.)), axis=1)
        return hidden.astype(np.float32)

    def reset(self):
        self.start(np.ones(self.num_envs, dtype=bool))
        self._reset_options()
        self._reset_seeds()
        return self.observe()

    def step_async(self, actions):
        self.action = actions

    def hazard_reward(self, accelerator, brake):
        frame = self.frame_indices()
        gap, actor_speed, pedestrian, reference_speed = self.hazards[frame, :4].T
        active = np.isfinite(gap)
        self.travel_difference += np.where(reference_speed >= 0, (self.speed - reference_speed) * DT, 0.)
        # The actor follows the recording. Correct its recorded clearance for ego travel.
        clearance = gap - self.travel_difference
        occupied = active & (pedestrian > 0)
        closing = (self.speed - actor_speed).clip(min=0.)
        braking_distance = closing**2 / (2 * 1.8)
        buffer = np.where(occupied, 2., 5. + 1.75 * closing)
        excess_closure = (buffer + braking_distance - clearance).clip(min=0., max=10.)
        self.hazard_acceleration[:] = (accelerator > .05) & (occupied | (excess_closure > 0.))
        self.hazard_proximity[:] = active & (clearance < .4)
        crossing_speed = np.sqrt(2 * 1.65 * (clearance - 4.).clip(0., 20.))
        crossing_speed = np.where(reference_speed < .25, 0., crossing_speed)
        crossing_cost = .72 * (self.speed - crossing_speed).clip(min=0.)**2 + 12. * accelerator
        return (1. - .17 * excess_closure**2 - 1.3 * accelerator * excess_closure
                - np.where(occupied, crossing_cost, 0.) - .10 * brake
                - 12. * self.hazard_proximity), active

    def step_wait(self):
        longitudinal = self.action[:, 0] - self.action[:, 1]
        accelerator = (longitudinal - PEDAL_DEADBAND).clip(0, 1)
        brake = (-longitudinal - PEDAL_DEADBAND).clip(0, 1)
        regen = REGEN_DECEL_MPS2 * (self.speed / 2).clip(0, 1) * (accelerator == 0)
        acceleration = self.acceleration_gain * accelerator - self.drag - self.speed_drag * self.speed
        acceleration -= regen
        acceleration -= self.friction_gain * brake
        if self.profile is not None:
            acceleration = self.acceleration + self.actuator_response * (acceleration - self.acceleration)
        acceleration_change = np.where(self.ticks > 0, acceleration - self.acceleration, 0)
        self.acceleration[:] = acceleration
        self.friction_brake[:] = brake
        # The legacy speed features saturate while the reward uses the physical speed.
        self.speed = (self.speed + DT * acceleration).clip(min=0)
        excess = (self.speed - MAX_SPEED).clip(min=0)
        reward = (1.0 - .13 * (self.speed - self.target_speed)**2 - self.excess_cost * excess**2
                  - .045 * acceleration**2 - self.friction_cost * brake)
        reward -= self.comfort_cost * acceleration_change**2
        if self.hazards is not None:
            hazard_reward, active = self.hazard_reward(accelerator, brake)
            reward = np.where(active, hazard_reward, reward)
        self.ticks += 1
        terminal = self.observe()
        done = self.ticks == HORIZON
        info = [{} for _ in done]
        for index in np.flatnonzero(done):
            info[index].update({"terminal_observation": terminal[index], "TimeLimit.truncated": True})
        self.start(done)
        terminal[done] = self.observe()[done]
        return terminal, reward, done, info

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


@torch.inference_mode()
def evaluate(policy, recordings, **dynamics):
    env = LongitudinalReplay(recordings, seed=14301, count=192, **dynamics)
    obs = env.reset()
    distance = np.zeros(env.num_envs)
    excess_speed = 0.0
    maximum_speed = 0.0
    returns = np.zeros(env.num_envs)
    peak_deceleration = np.zeros(env.num_envs)
    hard_braking_ticks = 0
    hazard_acceleration_ticks = 0
    hazard_proximity_ticks = 0
    settled_excess = 0.
    settling_ticks = round(2. / DT)
    for tick in range(HORIZON - 1):
        raw = policy.get_distribution(torch.from_numpy(obs)).distribution.mean.numpy()
        obs, reward, _, _ = env.step(raw)
        distance += env.speed * DT
        returns += reward
        peak_deceleration = np.maximum(peak_deceleration, -env.acceleration)
        hard_braking_ticks += int((env.friction_brake > .10).sum())
        if env.hazards is not None:
            hazard_acceleration_ticks += int(env.hazard_acceleration.sum())
            hazard_proximity_ticks += int(env.hazard_proximity.sum())
        excess = float((env.speed - MAX_SPEED).clip(min=0).mean())
        excess_speed += excess
        if tick >= settling_ticks:
            settled_excess += excess
        maximum_speed = max(maximum_speed, float(env.speed.max()))
    metrics = {"distance_mean_m": float(distance.mean()), "distance_p05_m": float(np.percentile(distance, 5)),
            "final_speed_mean_mps": float(env.speed.mean()), "final_speed_p05_mps": float(np.percentile(env.speed, 5)),
            "mean_speed_excess_mps": excess_speed / (HORIZON - 1), "maximum_speed_mps": maximum_speed,
            "mean_speed_excess_after_2s_mps": settled_excess / (HORIZON - 1 - settling_ticks),
            "final_speed_over_6_5_mps": int((env.speed > MAX_SPEED + .5).sum()),
            "peak_deceleration_p95_mps2": float(np.percentile(peak_deceleration, 95)),
            "strong_friction_brake_fraction": hard_braking_ticks / (env.num_envs * (HORIZON - 1)),
            "mean_reward": float(returns.mean()), "reward_p05": float(np.percentile(returns, 5)),
            "final_below_one_mps": int((env.speed < 1.0).sum())}
    if env.hazards is not None:
        metrics.update(hazard_acceleration_ticks=hazard_acceleration_ticks, hazard_proximity_ticks=hazard_proximity_ticks)
    return metrics


def pretrain_velocity(actor, recordings, steps, *, target_speed=TARGET_SPEED, dynamics_profile=None):
    """Use a short differentiable rollout to explore speeds in each cached scene."""
    frames = torch.from_numpy(np.concatenate(recordings))
    rng = torch.Generator().manual_seed(28168)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.007)
    max_speed = 2.2 * MAX_SPEED if actor.speed_response is not None else MAX_SPEED + .75
    throttle_gain, brake_gain, drag, speed_drag = 5.5, FRICTION_BRAKE_GAIN, .85, .065
    if dynamics_profile is not None:
        throttle_gain, brake_gain, drag, speed_drag = (
            sum(dynamics_profile[name]) / 2 for name in (
                "accelerator_gain", "friction_gain", "rolling_drag", "speed_drag"))
    for _ in range(steps):
        selected = torch.randint(len(frames), (192,), generator=rng)
        zero, effect = frames[selected].unbind(1)
        speed = torch.rand(len(selected), 1, generator=rng) * max_speed
        hidden = F.silu(zero + effect * (speed / MAX_SPEED).clamp(0, 1))
        if actor.speed_response is not None:
            hidden = torch.cat((hidden, (speed / MAX_SPEED - 1.).clamp_min(0.)), dim=1)
        actions = actor(hidden)
        signed = actions[:, :1] - actions[:, 1:]
        # Smooth the deadband and regen switch so near-zero commands receive gradients.
        throttle = F.softplus(signed - PEDAL_DEADBAND, beta=18)
        brake = F.softplus(-signed - PEDAL_DEADBAND, beta=18)
        regen = REGEN_DECEL_MPS2 * (speed / 2).clamp(0, 1) * torch.sigmoid(30 * (PEDAL_DEADBAND - signed))
        acceleration = throttle_gain * throttle - drag - speed_drag * speed - regen - brake_gain * brake
        projected = (speed + PRETRAIN_HORIZON_S * acceleration).clamp_min(0)
        loss = (projected - target_speed).square().mean() + .015 * actor.update.weight.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--empty-capture", type=Path, action="append", required=True)
    parser.add_argument("--validation-capture", type=Path, action="append", required=True)
    parser.add_argument("--preserve-capture", type=Path, action="append", required=True)
    parser.add_argument("--preserve-marking-strength", type=float, default=1.,
                        help="Lane-marking strength for the clips anchoring existing pedal behavior.")
    parser.add_argument("--hazard-capture", type=Path, action="append", default=[],
                        help="Replay a lead vehicle or crossing using recorded simulator clearance labels for reward.")
    parser.add_argument("--hazard-validation-capture", type=Path, action="append", default=[])
    parser.add_argument("--lane-marking-strength", type=float, default=1.,
                        help="Scale reconstructed ordinary lane paint in the empty-road recordings.")
    parser.add_argument("--exploration-log-std", type=float, default=-2.9,
                        help="Initial log standard deviation for exploration on cached observations.")
    parser.add_argument("--velocity-pretrain-steps", type=int, default=0,
                        help="Warm-start the pedals with a differentiable empty-road velocity objective.")
    parser.add_argument("--comfort-cost", type=float, default=0.,
                        help="Penalize abrupt changes in acceleration during empty-road PPO rollouts.")
    parser.add_argument("--dynamics-profile", type=Path,
                        help="JSON ranges for throttle gain, brake gain, drag, and actuator response.")
    parser.add_argument("--target-speed", type=float, default=TARGET_SPEED, help="Empty-road reward target in m/s.")
    parser.add_argument("--excess-cost", type=float, default=.5, help="Penalty on squared speed above the input range.")
    parser.add_argument("--friction-cost", type=float, default=.15, help="Penalty on friction brake use on empty roads.")
    parser.add_argument("--learn-overspeed", action="store_true",
                        help="Train pedal logits on measured speed above the normalized navigation range.")
    parser.add_argument("--overspeed-start-range", type=float, nargs=2, default=(MAX_SPEED + 1., 16.),
                        metavar=("MIN", "MAX"), help="Sample these starting speeds in high-speed replay episodes.")
    parser.add_argument("--freeze-pedal-readout", action="store_true",
                        help="Learn only the measured overspeed input, keeping the nominal pedal weights fixed.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    driver = SemanticDriver(args.checkpoint, "cpu")
    measured_overspeed = args.learn_overspeed or driver.policy.pedal_speed is not None
    if args.freeze_pedal_readout and not measured_overspeed:
        parser.error("--freeze-pedal-readout requires a measured overspeed input.")
    if bool(args.hazard_capture) != bool(args.hazard_validation_capture):
        parser.error("Provide both hazard training and validation captures.")
    if args.hazard_capture and (args.velocity_pretrain_steps or args.freeze_pedal_readout):
        parser.error("Hazard PPO learns the nominal pedal readout without velocity pretraining.")
    if {path.resolve() for path in args.hazard_capture} & {path.resolve() for path in args.hazard_validation_capture}:
        parser.error("Hazard training and validation need distinct captures.")
    lower_start, upper_start = args.overspeed_start_range
    if not MAX_SPEED <= lower_start < upper_start or not np.isfinite(upper_start):
        parser.error("Overspeed start bounds must be finite, ordered, and at least MAX_SPEED.")
    if not driver.signed_pedals or not driver.policy.lane_pose_context:
        parser.error("This training requires a learned lane policy with signed pedals.")
    strengths = (args.lane_marking_strength, args.preserve_marking_strength)
    if not all(0 <= strength <= 1 for strength in strengths) or (strengths != (1., 1.)
                                                               and driver.policy.voxel_lane is None):
        parser.error("Lane-marking strength must be in [0, 1] and reduction requires a voxel lane policy.")
    if (not np.isfinite(args.exploration_log_std) or args.velocity_pretrain_steps < 0
            or not all(np.isfinite(cost) and cost >= 0 for cost in (
                args.comfort_cost, args.excess_cost, args.friction_cost))
            or not np.isfinite(args.target_speed) or args.target_speed <= 0):
        parser.error("Use finite exploration and target speed, a positive target, and nonnegative costs and steps.")
    profile = read_dynamics(args.dynamics_profile) if args.dynamics_profile is not None else None
    args.output.mkdir(parents=True, exist_ok=False)
    hidden = driver.policy.head[0].out_features - LANE_CONTROL_HIDDEN
    recordings, validation, preservation = ([
        materialize(driver, path, hidden, anchors=anchor,
                    marking_strength=args.preserve_marking_strength if anchor else args.lane_marking_strength)
        for path in paths
    ] for paths, anchor in ((args.empty_capture, False), (args.validation_capture, False), (args.preserve_capture, True)))
    anchors = F.pad(torch.from_numpy(np.concatenate(preservation)).double(), (0, 1), value=1.0)
    # Changes in this null space leave the two original pedal logits fixed at the anchor exposures.
    _, singular, right = torch.linalg.svd(anchors, full_matrices=True)
    rank = int((singular > singular[0] * 2e-6).sum())
    basis = right[rank:].T.contiguous().float()
    assert basis.shape[1] > 0
    head = driver.policy.head[2]
    assert not head.weight[1:, hidden:].count_nonzero()
    speed_weight = driver.policy.pedal_speed.weight.detach() if driver.policy.pedal_speed is not None else None
    if measured_overspeed and speed_weight is None:
        speed_weight = torch.zeros((2, 1))
    dynamics = {"comfort_cost": args.comfort_cost, "measured_overspeed": measured_overspeed,
                "dynamics_profile": profile, "target_speed": args.target_speed,
                "excess_cost": args.excess_cost, "friction_cost": args.friction_cost,
                "overspeed_start_range": args.overspeed_start_range}
    train_hazards = val_hazards = val_hazard_features = None
    if args.hazard_capture:
        hazard_features, val_hazard_features = ([materialize(driver, path, hidden, anchors=False)
                                                for path in paths]
                                               for paths in (args.hazard_capture, args.hazard_validation_capture))
        train_hazards = [np.tile((np.inf, 0., 0., -1., 7), (len(recording), 1)).astype(np.float32)
                         for recording in recordings]
        train_hazards.extend(read_hazards(path) for path in args.hazard_capture)
        val_hazards = [read_hazards(path) for path in args.hazard_validation_capture]
        if not all(np.isfinite(np.concatenate(group)[:, 0]).any() for group in (train_hazards, val_hazards)):
            parser.error("Hazard training and validation must both include an occupied scene.")
        recordings.extend(hazard_features)
    env = LongitudinalReplay(recordings, seed=49012, count=64, hazards=train_hazards, **dynamics)
    model = PPO(CachedPedalPolicy, env, seed=49012, n_steps=64, batch_size=256, n_epochs=5, learning_rate=.0005,
                gamma=.98, target_kl=.025,
                policy_kwargs={"net_arch": {"pi": [], "vf": [64, 64]}, "base_weight": head.weight[1:, :hidden].detach(),
                               "base_bias": head.bias[1:].detach(), "basis": basis, "speed_weight": speed_weight,
                               "freeze_readout": args.freeze_pedal_readout,
                               "freeze_speed": bool(args.hazard_capture),
                               "log_std_init": args.exploration_log_std})
    report = {"anchor_frames": len(anchors), "anchor_rank": rank,
              "baseline": evaluate(model.policy, validation, **dynamics),
              "reward_target_mps": args.target_speed, "lane_marking_strength": args.lane_marking_strength,
              "exploration_log_std": args.exploration_log_std,
              "velocity_pretrain_steps": args.velocity_pretrain_steps, "comfort_cost": args.comfort_cost,
              "measured_overspeed": measured_overspeed, "frozen_pedal_readout": args.freeze_pedal_readout,
              "dynamics_profile": profile, "excess_cost": args.excess_cost, "friction_cost": args.friction_cost,
              "overspeed_start_range": args.overspeed_start_range,
              "rounds": []}
    if val_hazards is not None:
        report["hazards"] = {"train": [str(path) for path in args.hazard_capture],
                             "validation": [str(path) for path in args.hazard_validation_capture],
                             "baseline": evaluate(model.policy, val_hazard_features, hazards=val_hazards, **dynamics)}
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    best_score = -np.inf
    if args.velocity_pretrain_steps:
        pretrain_velocity(model.policy.action_net, recordings, args.velocity_pretrain_steps,
                          target_speed=args.target_speed, dynamics_profile=profile)
    for index in range(0 if args.velocity_pretrain_steps else 1, 9):
        if index:
            model.learn(32768, reset_num_timesteps=index == 1)
        metrics = evaluate(model.policy, validation, **dynamics)
        if val_hazards is not None:
            metrics["hazards"] = evaluate(model.policy, val_hazard_features, hazards=val_hazards, **dynamics)
        net = model.policy.action_net
        correction = (net.update.weight.detach() @ net.basis.T).cpu()
        anchor_change = float((anchors @ correction.T.double()).abs().max())
        report["rounds"].append({"steps": model.num_timesteps, "maximum_anchored_logit_change": anchor_change, **metrics})
        if args.velocity_pretrain_steps or args.comfort_cost or measured_overspeed or profile is not None:
            score = metrics["mean_reward"] + .25 * metrics["reward_p05"]
        else:
            score = metrics["distance_p05_m"] + .3 * metrics["distance_mean_m"] - 4 * metrics["mean_speed_excess_mps"]
        if val_hazards is not None:
            score += metrics["hazards"]["mean_reward"] - .002 * metrics["hazards"]["hazard_acceleration_ticks"]
        if score > best_score:
            best_score = score
            report["selected_steps"] = model.num_timesteps
            state = payload["policy"]
            state["head.2.weight"][1:, :hidden] = net.weight + correction[:, :-1]
            state["head.2.bias"][1:] = net.bias + correction[:, -1]
            if measured_overspeed:
                payload["pedal_speed_context"] = PEDAL_SPEED_CONTEXT
                state["pedal_speed.weight"] = net.speed_response.weight.detach().clone()
            pending = args.output / "candidate.pending.pt"
            torch.save(payload, pending)
            pending.replace(args.output / "candidate.pt")
        write_json(args.output / "training.json", report)
        print(report["rounds"][-1], flush=True)
    env.close()


if __name__ == "__main__":
    main()
