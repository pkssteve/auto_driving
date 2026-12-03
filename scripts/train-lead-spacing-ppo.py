"""Train the learned hazard readout on 3D replays of a braking and restarting lead."""

import argparse
from collections import deque
import json
from pathlib import Path
import runpy
from typing import NamedTuple

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from avlab.longitudinal import blend_pedals
from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver, decode_pedals


OFFSETS = np.linspace(-1., 1., 17, dtype=np.float32)


class ReplayTrack(NamedTuple):
    features: np.ndarray
    commands: np.ndarray
    reference: np.ndarray
    speed: np.ndarray
    gap: np.ndarray
    lead_speed: np.ndarray
    dt: float
    sampling_weight: float
    crossing_occupied: np.ndarray
    wheel_angle: np.ndarray | None = None
    reference_hazard: np.ndarray | None = None


def acceleration(command, speed, propulsion_gain, brake_gain):
    pedals = blend_pedals(max(0., command), max(0., -command), speed, regenerative=True)
    return (propulsion_gain * pedals.accelerator - brake_gain * pedals.friction_brake
            - pedals.regenerative_decel_mps2)


def measured_acceleration(coefficients, command, previous, speed, wheel_angle, prior_acceleration):
    """Predict a simulator step using fitted pedal response and acceleration history."""
    pedals = blend_pedals(max(0., command), max(0., -command), speed, regenerative=True)
    throttle, brake = pedals.accelerator, pedals.friction_brake
    old_throttle, old_brake = max(0., previous), max(0., -previous)
    brake_active, previously_active = float(brake >= .005), float(old_brake >= .005)
    speed_fraction = min(1., speed / 2.)
    history = min(12., max(-32., prior_acceleration))
    response = (
        throttle, -brake, -pedals.regenerative_decel_mps2, min(speed, 1.), speed * .2,
        speed * abs(wheel_angle) / 10., throttle * speed * .2, -brake * speed * .2,
        -brake * speed_fraction, throttle - old_throttle, old_brake - brake,
        -brake_active * speed_fraction, previously_active - brake_active,
        history, history * (brake > .005),
    )
    return float(coefficients @ response)


def continuous_force_acceleration(coefficients, commands, speed, prior_acceleration, dt):
    """Predict the optional CARLA body-force brake with recent pedal and motion samples."""
    command = commands[-1]
    pedals = blend_pedals(max(0., command), max(0., -command), speed, regenerative=True)
    throttle, brake, regen = pedals.accelerator, pedals.friction_brake, pedals.regenerative_decel_mps2
    friction = min(9. * brake, max(0., speed / dt - regen))
    rolling = float(speed > .005)
    low_speed = max(0., 1. - speed / 1.5)
    average_throttle = sum(max(0., x) for x in commands) / len(commands)
    average_brake = sum(max(0., -x) for x in commands) / len(commands)
    lag = float(np.clip(prior_acceleration, -12., 8.)) / 6.
    features = (
        rolling, throttle, speed / 3., speed**2 / 9., regen,
        throttle * speed / 2., brake * speed / 2., float(throttle == 0) * speed / 3.,
        throttle * low_speed, brake * low_speed, low_speed * rolling,
        average_throttle, average_brake, throttle - average_throttle, brake - average_brake,
        lag, throttle * lag, brake * lag,
    )
    acceleration_mps2 = 5.75 * throttle - friction - regen + coefficients @ features
    return float(np.clip(acceleration_mps2, -12., 8.))


class SpacingReplay(gym.Env):
    """Replay scene observations with speed and gap changes from the sampled action."""

    def __init__(self, tracks, *, readout_scale=1., crossing_penalty=0., restart_weight=0., clearance_weight=0.,
                 measured_response=None, continuous_response=None, fixed_gain_fraction=0., train_hazard=False,
                 short_gap_cost=0.):
        self.tracks = tracks
        self.readout_scale = readout_scale
        self.crossing_penalty = crossing_penalty
        self.restart_weight = restart_weight
        self.clearance_weight = clearance_weight
        self.short_gap_cost = short_gap_cost
        self.measured_response = measured_response
        self.continuous_response = continuous_response
        self.fixed_gain_fraction = fixed_gain_fraction
        self.train_hazard = train_hazard
        self.sampling = np.asarray([track.sampling_weight for track in tracks], dtype=np.float64)
        self.sampling /= self.sampling.sum()
        width = tracks[0].features.shape[1]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        limit = 1.0
        if train_hazard:
            limit += max(float(np.abs(track.reference_hazard).max()) for track in tracks)
        self.action_space = gym.spaces.Box(-limit, limit, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.track = self.tracks[self.np_random.choice(len(self.tracks), p=self.sampling)]
        lead_speed = self.track.lead_speed
        self.lead_resumed = np.maximum.accumulate(lead_speed < .25) & (lead_speed >= .5)
        self.tick = 0
        self.speed_error = 0.
        self.travel_error = 0.
        self.last_command_change = 0.
        self.last_acceleration_change = 0.
        self.propulsion_gain = self.np_random.uniform(4.7, 6.8)
        self.brake_gain = self.np_random.uniform(11., 15.)
        self.episode_response = self.measured_response
        self.episode_continuous_response = self.continuous_response
        self.recent_commands = deque(maxlen=6)
        self.reference_commands = deque(maxlen=6)
        if self.fixed_gain_fraction and self.np_random.random() < self.fixed_gain_fraction:
            self.episode_response = None
            self.episode_continuous_response = None
        return self.track.features[0].copy(), {}

    def step(self, action):
        track, i = self.track, self.tick
        offset = float(action[0])
        if self.train_hazard:
            offset -= self.track.reference_hazard[i]
        else:
            offset *= self.readout_scale
        command = float(np.interp(offset, OFFSETS, track.commands[i]))
        reference = track.reference[i]
        command_change = command - reference
        speed = max(0., track.speed[i] + self.speed_error)
        if self.episode_continuous_response is not None:
            previous_tick = max(0, i - 1)
            recorded_acceleration = (track.speed[i] - track.speed[previous_tick]) / track.dt
            self.recent_commands.append(command)
            self.reference_commands.append(reference)
            applied = continuous_force_acceleration(self.episode_continuous_response, self.recent_commands,
                                                    speed, recorded_acceleration + self.last_acceleration_change,
                                                    track.dt)
            baseline = continuous_force_acceleration(self.episode_continuous_response, self.reference_commands,
                                                     track.speed[i], recorded_acceleration, track.dt)
        elif self.episode_response is None:
            applied = acceleration(command, speed, self.propulsion_gain, self.brake_gain)
            baseline = acceleration(reference, track.speed[i], self.propulsion_gain, self.brake_gain)
        else:
            previous_tick = max(0, i - 1)
            previous = track.reference[previous_tick]
            recorded_acceleration = (track.speed[i] - track.speed[previous_tick]) / track.dt
            angle = track.wheel_angle[i]
            applied = measured_acceleration(self.episode_response, command, previous + self.last_command_change,
                                            speed, angle, recorded_acceleration + self.last_acceleration_change)
            baseline = measured_acceleration(self.episode_response, reference, previous, track.speed[i],
                                             angle, recorded_acceleration)
        old_speed_error = self.speed_error
        self.speed_error += track.dt * (applied - baseline - .45 * self.speed_error)
        self.speed_error = max(-track.speed[i], self.speed_error)
        self.last_acceleration_change = (self.speed_error - old_speed_error) / track.dt
        self.travel_error += track.dt * self.speed_error

        reward = -2.5 * command_change**2 - 1.2 * (command_change - self.last_command_change)**2 - .10 * offset**2
        if track.crossing_occupied[i]:
            reward -= self.crossing_penalty * max(0., command - .05)
        info = {"speed_mps": speed, "command": command}
        if np.isfinite(track.gap[i]):
            gap = track.gap[i] - self.travel_error
            closing = max(0., speed - track.lead_speed[i])
            desired = 2.5 + .65 * speed + closing**2 / 5.
            deficit = min(10., max(0., desired - gap))
            reward -= .5 * deficit**2 + 2.0 * max(0., command) * deficit
            if gap < 5. and closing > .1:
                reward -= self.short_gap_cost * max(0., command - .05)
            if self.clearance_weight:
                lost_clearance = max(0., min(track.gap[i], desired) - gap)
                reward -= self.clearance_weight * (lost_clearance**2 + .5 * lost_clearance)
                if gap < 5. and closing > .1:
                    reward -= self.clearance_weight * max(0., command - max(.05, reference))
            if track.lead_speed[i] >= .5 and gap >= 4.5:
                target = min(5., track.lead_speed[i] + .25 * max(0., gap - 6.))
                weight = .30 + self.restart_weight * self.lead_resumed[i]
                reward -= weight * max(0., target - speed)**2
            if self.lead_resumed[i]:
                info["distance_since_lead_resumed_m"] = speed * track.dt
            if gap < .4:
                reward -= 12.
            info.update(gap_m=gap, closing_mps=closing)
        self.last_command_change = command_change
        self.tick += 1
        finished = self.tick == len(track.features)
        return track.features[min(self.tick, len(track.features) - 1)].copy(), float(reward), False, finished, info


@torch.inference_mode()
def track_from_scene(case, scene, replay, policy, scene_maps, *, train_hazard=False):
    _, data, _ = scene
    recovery, raw, actions = (torch.from_numpy(array) for array in replay)
    width = policy.pedal_hazard[0].in_features
    inputs = recovery[:, :width]
    hidden = policy.pedal_hazard[1](policy.pedal_hazard[0](inputs))
    reference_hazard = policy.pedal_hazard[-1](hidden).squeeze(1).numpy() if train_hazard else None
    lane = policy.crossing_lane
    encoded = lane.encoder(scene_maps(scene)) if lane is not None else None
    offsets = recovery.new_tensor(OFFSETS)
    responses = []
    for offset in offsets:
        logits = raw + offset * raw.new_tensor([1., -1.])
        features = torch.cat((recovery[:, :-2], logits), dim=1)
        correction = policy.pedal_recovery(features)
        if lane is not None:
            correction = correction + lane.estimates(encoded, features)[1].unsqueeze(1)
        pedals = (logits + correction * raw.new_tensor([1., -1.])).tanh()
        output = decode_pedals(torch.cat((torch.zeros_like(correction), pedals), dim=1), signed=True)
        responses.append(output[:, 1] - output[:, 2])
    commands = torch.stack(responses, dim=1)
    reference = actions[:, 1] - actions[:, 2]
    torch.testing.assert_close(commands[:, len(offsets) // 2], reference, rtol=0., atol=2e-6)

    gap = np.full(len(recovery), np.inf)
    occupied = np.zeros(len(recovery), dtype=bool)
    if case["kind"] == "pedestrian":
        occupied = (data["gap"] > 0.) & (np.abs(data["lateral"]) <= 1.5)
    if case["kind"] == "lead":
        report = json.loads((Path(case["folder"]) / "report.json").read_text())
        matches = [episode for episode in report["results"]
                   if episode["controller"] == case.get("controller", "candidate")
                   and (case.get("seed") is None or episode["seed"] == case["seed"])]
        episode, = matches
        states = [episode["initial"], *episode["trace"][:-1]]
        gap = np.asarray([row["bumper_gap_m"] for row in states])
        comparable = [abs(row["actor_lateral_m"] - row["ego_lateral_m"]) <= 1.5 for row in states]
        gap = np.where(comparable, gap, np.inf)
    features = inputs if train_hazard else hidden
    return ReplayTrack(features.numpy(), commands.numpy(), reference.numpy(), data["measured_speed_mps"],
                       gap, data["actor_speed"], float(data["dt_s"]), float(case.get("weight", 1.)), occupied,
                       data["steering_angle_deg"], reference_hazard)


def replay_score(scene, track, baseline, actions):
    kind, data, _ = scene
    current = actions[:, 1] - actions[:, 2]
    original = baseline[:, 1] - baseline[:, 2]
    result = {"maximum_steering_change": float(np.abs(actions[:, 0] - baseline[:, 0]).max()),
              "mean_absolute_pedal_change": float(np.mean(np.abs(current - original))),
              "max_absolute_pedal_change": float(np.abs(current - original).max())}
    if kind == "lead":
        closing = track.speed - track.lead_speed
        risk = (track.gap < 5.) & (closing > .1)
        result["short_gap_ticks"] = int(risk.sum())
        result["accelerator_at_short_gap_ticks"] = int((risk & (actions[:, 1] > .05)).sum())
        stop = np.flatnonzero(track.lead_speed < .25)
        restart = np.flatnonzero((track.lead_speed >= .5) & (np.arange(len(current)) > stop[0])) if len(stop) else []
        if len(restart):
            after = current[restart[0]:restart[0] + round(1.5 / track.dt)]
            result["restart_mean_signed_pedal"] = float(after.mean())
    elif kind == "pedestrian":
        occupied = (data["gap"] > 0.) & (np.abs(data["lateral"]) <= 1.5)
        result["occupied_accelerator_ticks"] = int((occupied & (actions[:, 1] > .05)).sum())
    return result


def simulate_offsets(track, offsets, *, crossing_penalty=0., restart_weight=0., clearance_weight=0.,
                     measured_response=None, continuous_response=None, short_gap_cost=0.):
    """Evaluate fixed 3D replays using common sampled pedal gains."""
    env = SpacingReplay([track], crossing_penalty=crossing_penalty, restart_weight=restart_weight,
                        clearance_weight=clearance_weight, measured_response=measured_response,
                        continuous_response=continuous_response, short_gap_cost=short_gap_cost)
    rewards, gaps, close_ticks, restart_distances = [], [], [], []
    for seed in (113, 347, 809):
        env.reset(seed=seed)
        total = 0.
        count = 0
        distances = []
        after_restart = []
        for offset in offsets:
            _, reward, _, _, info = env.step([offset])
            total += reward
            if "gap_m" in info:
                distances.append(info["gap_m"])
                count += info["command"] > .05 and info["closing_mps"] > .1 and info["gap_m"] < 5.
            if "distance_since_lead_resumed_m" in info:
                after_restart.append(info["distance_since_lead_resumed_m"])
        rewards.append(total)
        if distances:
            gaps.append(min(distances))
            close_ticks.append(count)
        if after_restart:
            restart_distances.append(sum(after_restart))
    return {"mean_reward": float(np.mean(rewards)),
            "worst_bumper_gap_m": None if not gaps else float(min(gaps)),
            "mean_accelerator_at_short_gap_ticks": None if not close_ticks else float(np.mean(close_ticks)),
            "mean_distance_since_lead_resumed_m": None if not restart_distances else float(np.mean(restart_distances)),
            "maximum_absolute_readout_delta": float(np.max(np.abs(offsets)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--readout-scale", default=1., type=float,
                        help="Scale the experimental readout adjustment before applying it to pedals.")
    parser.add_argument("--crossing-penalty", default=0., type=float,
                        help="Training reward penalty for accelerating into an occupied crossing.")
    parser.add_argument("--restart-weight", default=0., type=float,
                        help="Add speed recovery weight after a stopped lead resumes moving at a safe gap.")
    parser.add_argument("--clearance-weight", default=0., type=float,
                        help="Penalize losing useful clearance and adding acceleration at short closing gaps.")
    response_options = parser.add_mutually_exclusive_group()
    response_options.add_argument("--measured-response", type=Path,
                                  help="Coefficients fitted to measured CARLA pedal and speed traces.")
    response_options.add_argument("--continuous-response", type=Path,
                                  help="Coefficients fitted to CARLA's experimental continuous brake force.")
    parser.add_argument("--fixed-gain-training-fraction", type=float, default=0.,
                        help="Fraction of training episodes that use fixed gains instead of the measured response.")
    parser.add_argument("--train-hazard", action="store_true",
                        help="Train both learned hazard layers instead of a final-layer adjustment.")
    parser.add_argument("--short-gap-cost", type=float, default=0.,
                        help="Training penalty for any positive acceleration in a short, closing lead gap.")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Choose at least one PPO round.")
    if not 0. < args.readout_scale <= 1.:
        parser.error("The readout scale must be above zero and at most one.")
    if not np.isfinite(args.crossing_penalty) or args.crossing_penalty < 0.:
        parser.error("The crossing penalty must be finite and non-negative.")
    if not np.isfinite(args.restart_weight) or args.restart_weight < 0.:
        parser.error("The restart weight must be finite and non-negative.")
    if not np.isfinite(args.clearance_weight) or args.clearance_weight < 0.:
        parser.error("The clearance weight must be finite and non-negative.")
    if not np.isfinite(args.short_gap_cost) or args.short_gap_cost < 0.:
        parser.error("The short-gap cost must be finite and non-negative.")
    if not 0. <= args.fixed_gain_training_fraction <= 1.:
        parser.error("The fixed-gain training fraction must be in [0, 1].")
    if args.fixed_gain_training_fraction and not (args.measured_response or args.continuous_response):
        parser.error("Mixed simulator training requires a measured response.")
    measured_response = None
    if args.measured_response:
        response = json.loads(args.measured_response.read_text())
        measured_response = np.asarray(response.get("coefficients"), dtype=np.float64)
        if (response.get("method") != "pedal-and-acceleration-history"
                or measured_response.shape != (15,) or not np.isfinite(measured_response).all()):
            parser.error("Provide 15 finite coefficients for the pedal-and-acceleration-history simulator.")
    continuous_response = None
    if args.continuous_response:
        response = json.loads(args.continuous_response.read_text())
        continuous_response = np.asarray(response.get("coefficients"), dtype=np.float64)
        if (response.get("method") != "continuous-force-prior-acceleration"
                or continuous_response.shape != (18,) or not np.isfinite(continuous_response).all()):
            parser.error("Provide 18 finite coefficients for the continuous brake force simulator.")
    torch.set_num_threads(1)
    driver = SemanticDriver(args.checkpoint, "cpu")
    policy = driver.policy
    if policy.pedal_hazard is None or policy.pedal_recovery is None or not driver.signed_pedals:
        parser.error("Provide a signed-pedal model with learned hazard and recovery layers.")
    scripts = Path(__file__).parent
    tape = runpy.run_path(str(scripts / "train-pedal-recovery.py"))
    scene_maps = runpy.run_path(str(scripts / "train-crossing-lane.py"))["scene_maps"]
    cases = json.loads(args.dataset.read_text())
    samples, tracks, baseline = {}, {}, {}
    for key, case in cases.items():
        sample = tape["prepare"](case, driver)
        replay = tape["replay"](driver, sample)
        samples[key], baseline[key] = sample, replay[-1]
        tracks[key] = track_from_scene(case, sample, replay, policy, scene_maps, train_hazard=args.train_hazard)
    training = [track for key, track in tracks.items() if cases[key]["split"] == "train"]
    if not any(np.isfinite(track.gap).any() for track in training):
        parser.error("Provide a lead recording with bumper clearances for training.")
    if any(not np.isfinite(track.sampling_weight) or track.sampling_weight <= 0. for track in training):
        parser.error("Specify positive finite sample weights.")
    if measured_response is not None and any(not np.isfinite(track.wheel_angle).all() for track in tracks.values()):
        parser.error("The measured simulator requires finite wheel angles.")

    replay_reward = {"crossing_penalty": args.crossing_penalty, "restart_weight": args.restart_weight,
                     "clearance_weight": args.clearance_weight, "measured_response": measured_response,
                     "continuous_response": continuous_response, "short_gap_cost": args.short_gap_cost}
    env = DummyVecEnv([lambda: SpacingReplay(training, readout_scale=args.readout_scale, train_hazard=args.train_hazard,
                                             fixed_gain_fraction=args.fixed_gain_training_fraction, **replay_reward)
                       for _ in range(8)])
    hazard = policy.pedal_hazard
    actor_layers = [hazard[0].out_features] if args.train_hazard else []
    agent = PPO("MlpPolicy", env, seed=23349, device="cpu", n_steps=128, batch_size=256, n_epochs=5,
                learning_rate=.00008 if args.train_hazard else .0002, gamma=.98, target_kl=.025,
                policy_kwargs={"net_arch": {"pi": actor_layers, "vf": [48, 32]},
                               "activation_fn": torch.nn.SiLU if args.train_hazard else torch.nn.Tanh,
                               "log_std_init": -3.3 if args.train_hazard else -2.})
    final = hazard[-1]
    frozen = {key: value.detach().clone() for key, value in hazard.state_dict().items()}
    with torch.no_grad():
        if args.train_hazard:
            agent.policy.mlp_extractor.policy_net[0].load_state_dict(hazard[0].state_dict())
            agent.policy.action_net.load_state_dict(final.state_dict())
        else:
            agent.policy.action_net.weight.zero_()
            agent.policy.action_net.bias.zero_()

    def score(outputs):
        return {key: replay_score(sample, tracks[key], baseline[key], outputs[key]) for key, sample in samples.items()}

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline_model = {key: simulate_offsets(track, np.zeros(len(track.features)), **replay_reward)
                      for key, track in tracks.items()}
    result = {"baseline": score(baseline), "baseline_physics_replay": baseline_model, "rounds": [], "dataset": cases,
              "readout_scale": args.readout_scale, "training_crossing_penalty": args.crossing_penalty,
              "training_restart_weight": args.restart_weight, "training_clearance_weight": args.clearance_weight}
    if measured_response is not None:
        result["measured_response"] = measured_response.tolist()
    if continuous_response is not None:
        result["continuous_response"] = continuous_response.tolist()
    has_response = measured_response is not None or continuous_response is not None
    if has_response:
        result["fixed_gain_training_fraction"] = args.fixed_gain_training_fraction
    if args.train_hazard:
        result["train_hazard"] = True
    if args.short_gap_cost:
        result["training_short_gap_cost"] = args.short_gap_cost
    fixed_gain_reward = replay_reward | {"measured_response": None, "continuous_response": None}
    try:
        for _ in range(args.rounds):
            agent.learn(8192, reset_num_timesteps=False)
            with torch.no_grad():
                if args.train_hazard:
                    first = agent.policy.mlp_extractor.policy_net[0].state_dict()
                    last = agent.policy.action_net.state_dict()
                    updates = {f"{index}.{key}": value for index, layer in ((0, first), (2, last))
                               for key, value in layer.items()}
                    hazard.load_state_dict({key: torch.lerp(value, updates[key], args.readout_scale)
                                            for key, value in frozen.items()})
                else:
                    final.weight.copy_(frozen["2.weight"] + args.readout_scale * agent.policy.action_net.weight)
                    final.bias.copy_(frozen["2.bias"] + args.readout_scale * agent.policy.action_net.bias)
            name = f"round-{agent.num_timesteps}.pt"
            payload["policy"] = policy.state_dict()
            torch.save(payload, args.output / name)
            measures = score({key: tape["replay"](driver, scene)[-1] for key, scene in samples.items()})
            physics, fixed_gain_physics = {}, {}
            with torch.no_grad():
                for key, track in tracks.items():
                    features = torch.from_numpy(track.features)
                    if args.train_hazard:
                        offset = hazard(features).squeeze(1).numpy() - track.reference_hazard
                    else:
                        offset = args.readout_scale * agent.policy.action_net(features).squeeze(1).numpy()
                    physics[key] = simulate_offsets(track, offset, **replay_reward)
                    if has_response:
                        fixed_gain_physics[key] = simulate_offsets(track, offset, **fixed_gain_reward)
            round_result = {"file": name, "steps": agent.num_timesteps, "metrics": measures, "physics_replay": physics}
            if fixed_gain_physics:
                round_result["fixed_gain_physics_replay"] = fixed_gain_physics
            result["rounds"].append(round_result)
            write_json(args.output / "training.json", result)
            print(name, {key: metrics for key, metrics in measures.items() if cases[key]["kind"] == "lead"},
                  flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
