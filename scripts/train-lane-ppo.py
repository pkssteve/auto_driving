"""Learn steering with PPO on randomized lane and vehicle geometry."""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv
import torch
from torch import nn

from avlab.lane_steering import LANE_CONTROL_HIDDEN, LANE_CONTROL_INPUTS, LANE_POSE_CONTEXT, LANE_POSE_SCALE, SteeringRange
from avlab.longitudinal import REGEN_DECEL_MPS2
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import REGEN_CONTEXT, STEERING_ANGLE_SCALE_DEG, STEERING_CONTEXT, SemanticDriver
from avlab.steering_response import wheel_features


DT = .05
WHEELBASE = 2.875
WHEEL_ANGLE_RAD = np.deg2rad(STEERING_ANGLE_SCALE_DEG)
HORIZON = 106


class BoundedSteering(ActorCriticPolicy):
    def __init__(self, *args, steering_limit=1.0, **kwargs):
        self.steering_limit = steering_limit
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())
        if self.steering_limit != 1.0:
            self.action_net.append(SteeringRange(self.steering_limit))


class LaneDynamics(VecEnv):
    """Parallel kinematic lanes with steering lag and a slower camera stream."""

    def __init__(self, count, seed, *, period=None, evaluation=False, steer_cost=.26, change_cost=.21,
                 steering_limit=1.0, reference_cost=0.0, horizon=HORIZON, margin_cost=0.0,
                 steering_response_range=(.36, .90), recovery_cost=0.0, independent_start_poses=None,
                 late_offset_cost=0.0, exposure_dropout=0.0, exposure_dropout_burst=1, calibrated_wheel=None):
        self.rng = np.random.default_rng(seed)
        self.exposure_rng = np.random.default_rng(np.random.SeedSequence([seed, 7303]))
        self.exposure_dropout = exposure_dropout
        self.dropout_burst = exposure_dropout_burst
        if self.dropout_burst < 1 or (self.dropout_burst > 1
                                      and self.exposure_dropout > self.dropout_burst / (self.dropout_burst + 1)):
            raise ValueError("A missing-exposure burst requires a valid rate and a positive length.")
        self.missing_exposures = np.zeros((horizon + 1, count), dtype=bool)
        self.period = period
        self.evaluation = evaluation
        self.steer_cost = steer_cost
        self.change_cost = change_cost
        self.reference_cost = reference_cost
        self.margin_cost = margin_cost
        self.recovery_cost = recovery_cost
        self.steering_response_range = steering_response_range
        self.calibrated_wheel = calibrated_wheel
        self.late_offset_cost = late_offset_cost
        self.independent_start_poses = independent_start_poses
        self.horizon = horizon
        self.data = np.zeros((count, LANE_CONTROL_INPUTS), dtype=np.float32)
        for name in ("lateral", "heading", "wheel", "steer", "speed", "target_speed", "curvature",
                     "effective_grip", "steering_gain", "steering_response", "lateral_bias", "heading_bias", "regen"):
            setattr(self, name, np.zeros(count, dtype=np.float64))
        self.ticks = np.zeros(count, dtype=int)
        self.travelled_m = np.zeros(count)
        self.exposure_period = np.zeros(count, dtype=int)
        self.rewards = np.zeros(count)
        self.side = np.arange(count) % 3 - 1
        super().__init__(count, gym.spaces.Box(-np.inf, np.inf, (LANE_CONTROL_INPUTS,), dtype=np.float32),
                         gym.spaces.Box(-steering_limit, steering_limit, (1,), dtype=np.float32))

    def _start(self, mask):
        count = int(mask.sum())
        if not count:
            return
        if self.independent_start_poses is not None:
            offset, heading = self.independent_start_poses
            if self.evaluation:
                heading_side = (np.arange(self.num_envs)[mask] // 3) % 3 - 1
                self.lateral[mask] = offset * self.side[mask]
                self.heading[mask] = heading * heading_side
            else:
                self.lateral[mask] = self.rng.uniform(-offset, offset, count)
                self.heading[mask] = self.rng.uniform(-heading, heading, count)
        elif self.evaluation:
            self.lateral[mask] = .75 * self.side[mask]
            self.heading[mask] = np.deg2rad(4) * self.side[mask]
        else:
            self.lateral[mask] = self.rng.uniform(-1.15, 1.15, count)
            self.heading[mask] = np.clip(.11 * self.lateral[mask] + self.rng.normal(0, .07, count), -.28, .28)
        self.speed[mask] = self.rng.uniform(3.4, 5.6, count)
        self.target_speed[mask] = self.rng.uniform(2.45, 5.95, count)
        self.curvature[mask] = self.rng.uniform(-.014, .014, count)
        self.effective_grip[mask] = self.rng.uniform(.44, 1.05, count)
        self.steering_gain[mask] = self.rng.uniform(0.92, 1.22, count)
        minimum_response, maximum_response = self.steering_response_range
        self.steering_response[mask] = self.rng.uniform(minimum_response, maximum_response, count)
        self.lateral_bias[mask] = self.rng.normal(0, .055, count)
        self.heading_bias[mask] = self.rng.normal(0, .014, count)
        self.exposure_period[mask] = self.period or self.rng.choice([5, 7, 10, 14], count)
        self._sample_missing_exposures(mask, count)
        for state in (self.wheel, self.steer, self.regen, self.ticks, self.travelled_m, self.rewards):
            state[mask] = 0

    def _sample_missing_exposures(self, mask, count):
        if not self.exposure_dropout:
            return
        if self.dropout_burst == 1:
            self.missing_exposures[1:, mask] = self.exposure_rng.random((self.horizon, count)) < self.exposure_dropout
            return
        self.missing_exposures[1:, mask] = False
        active = np.flatnonzero(mask)
        periods = self.exposure_period[mask]
        probability = self.exposure_dropout / (self.dropout_burst * (1. - self.exposure_dropout))
        remaining = np.zeros(count, dtype=int)
        for exposure in range(1, self.horizon // periods.min() + 1):
            started = (remaining == 0) & (self.exposure_rng.random(count) < probability)
            remaining[started] = self.dropout_burst + 1
            scheduled = exposure * periods
            lost = (remaining > 1) & (scheduled <= self.horizon)
            self.missing_exposures[scheduled[lost], active[lost]] = True
            remaining = (remaining - 1).clip(min=0)

    def _fresh_exposures(self):
        return (self.ticks % self.exposure_period == 0) & ~self.missing_exposures[self.ticks, np.arange(self.num_envs)]

    def _observe(self, geometry_curvature=None):
        fresh = self._fresh_exposures()
        y = -self.lateral[fresh] + self.lateral_bias[fresh]
        theta = -self.heading[fresh] + self.heading_bias[fresh]
        slope = np.tan(theta)
        curve = (self.curvature if geometry_curvature is None else geometry_curvature)[fresh]
        self.data[fresh, 0] = LANE_POSE_SCALE[0] * (y + 2 * slope + 2 * curve)
        self.data[fresh, 1] = LANE_POSE_SCALE[1] * (slope + 5 * curve)
        self.data[fresh, 2] = LANE_POSE_SCALE[2] * np.arctan2(y + 8 * slope + 32 * curve, 8.0)
        self.data[:, 3] = np.minimum(1, self.speed / MAX_SPEED)
        self.data[:, 4] = self.wheel / WHEEL_ANGLE_RAD
        self.data[:, 5] = self.regen / REGEN_DECEL_MPS2
        return self.data.copy()

    def reset(self):
        self._start(np.ones(self.num_envs, dtype=bool))
        self._reset_seeds()
        self._reset_options()
        return self._observe()

    def step_async(self, actions):
        self.pending = actions[:, 0]

    def _advance_speed(self):
        speed_change = .026 * (self.target_speed - self.speed)
        self.regen = (-speed_change / DT).clip(0, REGEN_DECEL_MPS2)
        self.speed += speed_change

    def _advance_steering(self, command):
        if self.calibrated_wheel is None:
            self.wheel += self.steering_response * (self.steering_gain * command - self.wheel)
            return
        names, coefficients = self.calibrated_wheel
        inputs = wheel_features(np.rad2deg(self.wheel), command, self.steer, self.speed, names)
        self.wheel[:] = np.deg2rad((inputs @ coefficients).clip(-70., 70.))

    def step_wait(self):
        steer = self.pending.clip(-.75, .75)
        reference = 1.1 * self.data[:, 2] / LANE_POSE_SCALE[2]
        self._advance_steering(steer)
        self._advance_speed()
        forward = self.speed * DT
        self.travelled_m += forward * np.cos(self.heading)
        self.lateral += forward * np.sin(self.heading)
        self.heading += forward * (self.effective_grip / WHEELBASE * np.tan(self.wheel) - self.curvature)
        self.ticks += 1
        left_lane = (np.abs(self.lateral) > 1.84) | (np.abs(self.heading) > .65)
        timed_out = (self.ticks >= self.horizon) & ~left_lane
        done = left_lane | timed_out
        margin_error = np.maximum(abs(self.lateral) - .25, 0)
        reward = (
            1.0 - 3.4 * abs(self.lateral) - 1.5 * abs(self.heading)
            - self.steer_cost * steer**2 - self.change_cost * abs(steer - self.steer)
            - self.reference_cost * (steer - reference)**2 - 55.0 * left_lane
            - self.margin_cost * margin_error
            - self.recovery_cost * margin_error * (self.ticks * DT <= 2.)
            - self.late_offset_cost * self.lateral**2 * (self.ticks * DT >= 3.)
        ).astype(np.float32)
        self.steer = steer
        self.rewards += reward
        observation = self._observe()
        infos = [{"TimeLimit.truncated": bool(truncated)} for truncated in timed_out]
        if done.any():
            for index in np.flatnonzero(done):
                infos[index].update(terminal_observation=observation[index], episode={
                    "r": float(self.rewards[index]), "l": int(self.ticks[index]), "t": 0.0,
                }, terminal_lateral_m=float(self.lateral[index]))
            self._start(done)
            first = self._observe()
            observation[done] = first[done]
        return observation, reward, done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))


@torch.inference_mode()
def measure(model, period, seed):
    env = LaneDynamics(192, seed, period=period, evaluation=True)
    obs = env.reset()
    crashed = np.zeros(env.num_envs, dtype=bool)
    first_recovered = np.full(env.num_envs, -1)
    centered = np.zeros(env.num_envs, dtype=int)
    final_center = np.ones(env.num_envs, dtype=bool)
    cumulative_error = np.zeros(env.num_envs)
    for tick in range(1, HORIZON + 1):
        actions = model.policy.get_distribution(torch.from_numpy(obs)).distribution.mean.numpy()
        obs, _, done, infos = env.step(actions)
        crashed |= done & ~np.array([row["TimeLimit.truncated"] for row in infos])
        lateral = np.abs(env.lateral).copy()
        if done.any():
            lateral[done] = [abs(row["terminal_lateral_m"]) for row, ended in zip(infos, done, strict=True) if ended]
        in_center = (lateral <= .30) & ~crashed
        centered = np.where(in_center, centered + 1, 0)
        first_recovered = np.where((first_recovered < 0) & (centered >= 11), tick - 10, first_recovered)
        if HORIZON - 20 <= tick:
            final_center &= in_center
        cumulative_error += np.where(crashed, 1.84, lateral)
    result = {}
    for label, side in (("left", -1), ("center", 0), ("right", 1)):
        row = env.side == side
        passed = (first_recovered >= 0) & (first_recovered * DT <= 3) & final_center & ~crashed
        result[label] = {"passed": int(passed[row].sum()), "count": int(row.sum()),
                         "departures": int(crashed[row].sum()), "mean_abs_lateral_m": float(cumulative_error[row].mean() / HORIZON)}
    env.close()
    return result


def export(ppo, source, output):
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if payload.get("lane_pose_context"):
        raise ValueError("Choose the source checkpoint that supplies the pedal policy.")
    payload.pop("lane_steering", None)
    payload.pop("lane_angle", None)
    state = payload["policy"]
    extra = int("steering_context" not in payload) + int("regen_context" not in payload)
    payload["steering_context"] = STEERING_CONTEXT
    payload["regen_context"] = REGEN_CONTEXT
    payload["lane_pose_context"] = LANE_POSE_CONTEXT
    payload["steering_limit"] = ppo.policy.steering_limit
    first = ppo.policy.mlp_extractor.policy_net[0]
    last = ppo.policy.action_net[0]
    state["head.0.weight"] = torch.block_diag(nn.functional.pad(state["head.0.weight"], (0, extra)), first.weight.detach())
    state["head.0.bias"] = torch.cat((state["head.0.bias"], first.bias.detach()))
    out = nn.functional.pad(state["head.2.weight"], (0, LANE_CONTROL_HIDDEN))
    out[0].zero_()
    out[0, -LANE_CONTROL_HIDDEN:] = last.weight[0].detach()
    state["head.2.weight"] = out
    state["head.2.bias"][0] = last.bias[0].detach()
    torch.save(payload, output)
    SemanticDriver(output, "cpu")


def initialize_steering(model, seed, limit):
    """Initialize the actor from a camera-angle reference on generated poses."""
    env = LaneDynamics(4096, seed)
    samples = torch.from_numpy(env.reset())
    # Augment the image-derived geometry with wheel and regeneration feedback.
    rng = torch.Generator().manual_seed(seed)
    samples[:, 4] = .6 * torch.rand(len(samples), generator=rng) - .3
    samples[:, 5] = torch.rand(len(samples), generator=rng)
    target = (1.1 * samples[:, 2:3] / LANE_POSE_SCALE[2]).clamp(-.95 * limit, .95 * limit)
    weights = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    adam = torch.optim.Adam(weights, lr=.004)
    for _ in range(28):
        for batch in torch.randperm(len(samples), generator=rng).split(256):
            predicted = model.policy.get_distribution(samples[batch]).distribution.mean
            loss = nn.functional.mse_loss(predicted, target[batch])
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--period", type=int, default=7)
    parser.add_argument("--seed", type=int, default=4827)
    parser.add_argument("--steer-cost", type=float, default=.26)
    parser.add_argument("--change-cost", type=float, default=.21)
    parser.add_argument("--steering-limit", type=float, default=1.0)
    parser.add_argument("--initialize-from-reference", action="store_true")
    parser.add_argument("--reference-cost", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.rounds, args.period) < 1:
        parser.error("--rounds and --period must be positive.")
    if not all(np.isfinite(value) and value >= 0 for value in (args.steer_cost, args.change_cost, args.reference_cost)):
        parser.error("Steering costs must be finite and nonnegative.")
    if not 0 < args.steering_limit <= 1:
        parser.error("Steering limit must be within (0,1].")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    env = LaneDynamics(64, args.seed, steer_cost=args.steer_cost, change_cost=args.change_cost,
                       steering_limit=args.steering_limit, reference_cost=args.reference_cost)
    model = PPO(BoundedSteering, env, seed=args.seed, device="cpu", n_steps=64,
                batch_size=256, n_epochs=6, learning_rate=.00012 if args.initialize_from_reference else .00035,
                gamma=.99, gae_lambda=.95, target_kl=.025,
                policy_kwargs={"activation_fn": nn.SiLU, "net_arch": {"pi": [LANE_CONTROL_HIDDEN], "vf": [64, 64]},
                               "log_std_init": -1.7 + np.log(args.steering_limit), "steering_limit": args.steering_limit})
    history = {"rounds": [], "camera_period_ticks": args.period, "steps_per_round": 65536,
               "seed": args.seed, "checkpoint": str(args.checkpoint),
               "steer_cost": args.steer_cost, "change_cost": args.change_cost, "steering_limit": args.steering_limit,
               "initialize_from_reference": args.initialize_from_reference, "reference_cost": args.reference_cost}
    if args.initialize_from_reference:
        initialize_steering(model, args.seed + 5, args.steering_limit)
        history["initial_validation"] = measure(model, args.period, seed=args.seed + 1)
    best = None
    for index in range(args.rounds):
        model.learn(65536, reset_num_timesteps=index == 0)
        score = measure(model, args.period, seed=args.seed + 1)
        rank = (sum(row["passed"] for row in score.values()), -sum(row["departures"] for row in score.values()),
                -sum(row["mean_abs_lateral_m"] for row in score.values()))
        history["rounds"].append({"steps": model.num_timesteps, "validation": score})
        if best is None or rank > best:
            best = rank
            history["selected_steps"] = model.num_timesteps
            history["selected_validation"] = score
            model.save(args.output / "steering-ppo.zip")
            export(model, args.checkpoint, args.output / "lane-ppo.pt")
        write_json(args.output / "training.json", history)
        print(model.num_timesteps, score, flush=True)
    env.close()


if __name__ == "__main__":
    main()
