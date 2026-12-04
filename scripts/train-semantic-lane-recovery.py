"""Learn a bounded steering correction in live CARLA using the full 3D policy."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import torch
from torch import nn

from avlab.carla_env import DT
from avlab.dynamic_carla import MovingHazardEnv
from avlab.semantic_world import SemanticDriver, decode_pedals
from avlab.voxel_lane import attenuate_lane_markings

TRAIN_ROADS = (39, 41)
TEST_ROADS = (35, 47, 51)
SCALE = 0.12
EPISODE_TICKS = 60
CAMERA_EVERY = 14


class LaneRecovery(gym.Env):
    def __init__(self, port, base_checkpoint, alternate_exposure=False,
                 recovery_curriculum=False, continuous_rendering=False, camera_every=CAMERA_EVERY,
                 reconstruction_every=None):
        if camera_every < 1:
            raise ValueError("Camera cadence must be at least one physics tick.")
        if reconstruction_every is None:
            reconstruction_every = camera_every
        if reconstruction_every < camera_every or reconstruction_every % camera_every:
            raise ValueError("Reconstruction cadence must be a positive multiple of the camera cadence.")
        self.reconstruction_every = reconstruction_every
        self.driver = SemanticDriver(base_checkpoint, "cpu")
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.steering_feature_count = self.driver.policy.base_feature_count
        width = self.steering_feature_count + 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        args = SimpleNamespace(port=port, town="Town04", pedestrian_conflict=False, start_stopped=False,
                               approach_prepare_progress=23., lane_start_offset=0., lane_start_heading=0.,
                               lane_road=(39, -1), lane_runway_m=24., pedestrian_release_delay=None,
                               capture_only_rendering=not continuous_rendering,
                               fixed_camera_exposure=True, camera_every=camera_every)
        self.sim = MovingHazardEnv(args, "lane")
        self.alternate_exposure = alternate_exposure
        self.recovery_curriculum = recovery_curriculum
        self.episode = 0
        self.evaluation = None
        self.evaluation_marking_strength = 1.
        self.evaluation_fixed_exposure = True
        self.marking_strength = 1.

    def measure(self, observation):
        speed = self.driver.observed_speed(observation["nav"][0], self.sim.state["speed"])
        if self.frame is None or (self.frame != self.sim.camera_frame_id
                                  and self.tick - self.last_capture >= self.reconstruction_every):
            geometry, semantics = self.driver.observe(observation["camera"], speed, time_s=self.tick * DT)
            self.scene = geometry, attenuate_lane_markings(semantics, self.marking_strength)
            self.frame = self.sim.camera_frame_id
            self.observed_frames += 1
            self.last_capture = self.tick
        with torch.inference_mode():
            angle = self.sim.front_wheel_angle_deg()
            regen = self.sim.regenerative_decel_mps2
            model_input = self.driver.policy_features(*self.scene, speed, steering_angle_deg=angle,
                                                      regenerative_decel_mps2=regen)
            requested = self.driver.policy.actions(model_input, model_input.new_tensor([speed]))[0]
            self.base = decode_pedals(requested, signed=self.driver.signed_pedals).cpu().numpy()
        self.angle, self.regen = angle, regen
        return np.concatenate((model_input[0, :self.steering_feature_count].cpu().numpy(), np.asarray(
            [self.base[0], (self.tick - self.last_capture) * DT], dtype=np.float32)))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.evaluation is None:
            self.marking_strength = 1.
            road = TRAIN_ROADS[(self.episode // 2) % len(TRAIN_ROADS)]
            direction = -1 if self.episode % 2 == 0 else 1
            offset = direction * self.np_random.uniform(.32, .67)
            heading = direction * self.np_random.uniform(1.5, 3.7)
            if self.recovery_curriculum:
                group = self.episode // 2
                amplitudes = ((.24, .45), (.40, .62), (.48, .72))
                minimum, maximum = amplitudes[min(group // 3, len(amplitudes)-1)]
                offset = direction * self.np_random.uniform(minimum, maximum)
                heading = self.np_random.uniform(-4.2, 4.2)
                self.marking_strength = (1., .25, 0.)[group % 3]
                self.sim.fixed_camera_exposure = (group + group // 2) % 2 == 0
            elif self.alternate_exposure:
                self.sim.fixed_camera_exposure = (self.episode // 2 + self.episode // 4) % 2 == 0
        else:
            road, offset, heading = self.evaluation
            self.sim.fixed_camera_exposure = self.evaluation_fixed_exposure
            self.marking_strength = self.evaluation_marking_strength
        self.episode += 1
        self.sim.lane_road = road, -1
        self.sim.lane_start = offset, heading
        self.sim.prepare(58830 + road)
        self.driver.reset()
        camera = self.sim.begin_live_images()
        self.sim.event_active = True
        self.tick, self.frame = 0, None
        self.trace = []
        self.observed_frames = 0
        self.origin = self.sim.state["progress"]
        self.last_progress = self.origin
        self.initial = {"road": road, "initial_lateral_m": self.sim.state["lateral"],
                        "initial_heading_deg": self.sim.staged_lane_heading,
                        "fixed_camera_exposure": self.sim.fixed_camera_exposure, "marking_strength": self.marking_strength,
                        "initial_progress_m": self.origin, "initial_speed_mps": self.sim.state["speed"],
                        "rgb_sha256": hashlib.sha256(camera["camera"].tobytes()).hexdigest()}
        model_input = self.measure(camera)
        scene_digest = hashlib.sha256()
        for evidence in self.scene:
            scene_digest.update(evidence.detach().cpu().contiguous().numpy().tobytes())
        self.initial["reconstructed_scene_sha256"] = scene_digest.hexdigest()
        self.initial["steering_features_sha256"] = hashlib.sha256(model_input.tobytes()).hexdigest()
        print("staged", self.initial, flush=True)
        model_speed = self.driver.observed_speed(camera["nav"][0], self.sim.state["speed"])
        native = self.driver.control(*self.scene, model_speed, steering_angle_deg=self.angle,
                                     regenerative_decel_mps2=self.regen)
        np.testing.assert_allclose(self.base, native, rtol=0, atol=2e-6)
        return model_input, self.initial

    def step(self, correction):
        before = abs(self.sim.state["lateral"])
        observed_angle, observed_regen = self.angle, self.regen
        action = self.base.copy()
        limit = min(.75, self.driver.policy.steering_limit)
        action[0] = np.clip(action[0] + SCALE * correction[0], -limit, limit)
        actual_correction = float(action[0] - self.base[0])
        self.driver.remember_action(action)
        observation, reward, terminal, truncated, info = self.sim.step(action)
        self.tick += 1
        state = self.sim.state
        lateral_error = abs(state["lateral"])
        yaw_error = abs(state["heading_error_rad"])
        reward += 2.5 * (before - lateral_error) - 0.45 * lateral_error - 0.4 * yaw_error
        if self.recovery_curriculum:
            progress = max(0., state["progress"] - self.last_progress)
            center_proximity = max(0., 1. - lateral_error / .30)
            heading_alignment = max(0., 1. - yaw_error / np.deg2rad(8.))
            reward += 2.0 * min(progress, .50) * center_proximity * heading_alignment
        self.last_progress = state["progress"]
        reward -= 0.035 * float(correction[0] ** 2)
        self.trace.append({"lateral_error_m": lateral_error, "heading_error_rad": yaw_error,
                           "progress_m": state["progress"] - self.origin, "speed_mps": state["speed"],
                           "front_wheel_angle_deg": observed_angle, "observed_regen_mps2": observed_regen,
                           "applied_steering_correction": actual_correction,
                           "accelerator": float(action[1]), "brake": float(action[2])})
        timed_out = self.tick >= EPISODE_TICKS and not terminal
        if terminal or truncated or timed_out:
            info["lane_result"] = self.summary(info["outcome"] if not timed_out else "time_limit")
        return self.measure(observation), reward, terminal, truncated or timed_out, info

    def summary(self, outcome):
        lateral = [row["lateral_error_m"] for row in self.trace]
        angle = [row["front_wheel_angle_deg"] for row in self.trace]
        return {**self.initial, "outcome": outcome, "ticks": len(self.trace),
                "mean_lateral_error_m": float(np.mean(lateral)), "max_lateral_error_m": float(max(lateral)),
                "last_lateral_error_m": float(lateral[-1]),
                "distance_m": self.trace[-1]["progress_m"],
                "maximum_applied_steering_correction": max(abs(row["applied_steering_correction"]) for row in self.trace),
                "complete_camera_exposures_used_for_control": self.observed_frames,
                "observed_wheel_angle_range_deg": [float(min(angle)), float(max(angle))],
                "regenerative_observations": sum(row["observed_regen_mps2"] > 0 for row in self.trace)}

    def close(self):
        self.sim.close()


class Checkpoint(BaseCallback):
    def __init__(self, folder, report):
        super().__init__()
        self.folder, self.report = folder, report

    def _on_step(self):
        for info in self.locals["infos"]:
            if "lane_result" in info:
                self.report["training_episodes"].append(info["lane_result"])
        return time.time() < self.report["end_epoch"]

    def _on_rollout_start(self):
        if self.num_timesteps:
            self.save()

    def save(self):
        self.model.save(self.folder / "ppo-pending.zip")
        (self.folder / "ppo-pending.zip").replace(self.folder / "ppo.zip")
        self.report["trained_simulator_ticks"] = self.num_timesteps
        self.report["gradient_updates"] = self.model._n_updates
        write(self.folder, self.report)


def write(folder, result):
    temp = folder / "scores.pending"
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(folder / "scores.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--end-epoch", required=True, type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-evaluation", action="store_true")
    parser.add_argument("--evaluation-only", action="store_true")
    parser.add_argument("--continuous-rendering", action="store_true",
                        help="Keep the renderer active during each driving episode.")
    parser.add_argument("--alternate-exposure", action="store_true", help="Include both fixed and automatic exposure in training.")
    parser.add_argument("--recovery-curriculum", action="store_true",
                        help="Train steering across alternating exposure, fading 3D lane features, and independent start headings.")
    parser.add_argument("--test-road", type=int, action="append")
    parser.add_argument("--test-offset", type=float, action="append")
    parser.add_argument("--test-case", action="append", nargs=2, metavar=("ROAD", "OFFSET"))
    parser.add_argument("--condition", action="append", nargs=4, metavar=("ROAD", "OFFSET", "PAINT", "EXPOSURE"),
                        help="Pair with 3D lane paint in [0, 1] and fixed or auto camera exposure.")
    args = parser.parse_args()
    if args.evaluation_only and not args.resume:
        parser.error("--evaluation-only requires --resume")
    roads = args.test_road or TEST_ROADS
    offsets = args.test_offset or (-.55, .55)
    pairs = ([(int(road), float(offset)) for road, offset in args.test_case] if args.test_case
             else [(road, offset) for road in roads for offset in offsets])
    try:
        cases = ([(int(road), float(offset), float(paint), exposure) for road, offset, paint, exposure in args.condition]
                 if args.condition else [(road, offset, 1., "fixed") for road, offset in pairs])
    except ValueError as error:
        parser.error(str(error))
    if any(not 0 <= paint <= 1 or exposure not in ("fixed", "auto") for _, _, paint, exposure in cases):
        parser.error("Condition paint must be between 0 and 1 and exposure must be fixed or auto.")
    if len(cases) != len(set(cases)):
        parser.error("Each evaluation condition must be unique.")
    if any(not 0 < abs(offset) <= 1.1 for _, offset, _, _ in cases):
        parser.error("Provide nonzero lane offsets up to 1.1 m.")
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=False)
    env = LaneRecovery(args.port, args.base_checkpoint, alternate_exposure=args.alternate_exposure,
                       recovery_curriculum=args.recovery_curriculum,
                       continuous_rendering=args.continuous_rendering)
    report = {"base_checkpoint": str(args.base_checkpoint), "training_roads": TRAIN_ROADS,
              "evaluation_roads": sorted({road for road, _, _, _ in cases}),
              "conditions": cases,
              "end_epoch": args.end_epoch, "steering_scale": SCALE,
              "continuous_rendering": args.continuous_rendering,
              "alternate_training_exposure": args.alternate_exposure,
              "recovery_curriculum": args.recovery_curriculum,
              "aligned_forward_reward": {
                  "weight": 2.0, "progress_cap_m": 0.50, "center_radius_m": 0.30,
                  "heading_limit_deg": 8.0,
              } if args.recovery_curriculum else None,
              "training_episodes": [], "evaluation": {}}
    write(args.output, report)
    try:
        if args.resume:
            agent = PPO.load(args.resume, env=env, device="cpu")
            report["comparison_candidate"] = str(args.resume)
            report["candidate_simulator_ticks"] = agent.num_timesteps
        else:
            agent = PPO("MlpPolicy", env, seed=202613, device="cpu", n_steps=64, batch_size=32,
                        n_epochs=6, target_kl=.035, learning_rate=.00035,
                        policy_kwargs={"net_arch": {"pi": [32, 16], "vf": [48, 32]},
                                       "activation_fn": nn.SiLU, "log_std_init": -1.5})
            with torch.no_grad():
                agent.policy.action_net.weight.zero_()
                agent.policy.action_net.bias.zero_()
        if not args.evaluation_only:
            monitor = Checkpoint(args.output, report)
            agent.learn(args.steps, callback=monitor, reset_num_timesteps=not args.resume)
            monitor.save()
        if args.no_evaluation:
            return
        if any(paint != 1. for _, _, paint, _ in cases) and env.driver.policy.voxel_lane is None:
            raise ValueError("Reduced lane paint requires a policy reading voxel lane evidence.")
        for road, offset, paint, exposure in cases:
            if time.time() + 120 >= args.end_epoch:
                return
            rows = {}
            label = f"{road}-{offset:+.2f}-{paint:g}-{exposure}"
            env.evaluation_marking_strength = paint
            env.evaluation_fixed_exposure = exposure == "fixed"
            for name in ("baseline", "trained"):
                env.evaluation = (road, offset, np.sign(offset) * 3.0)
                observed, _ = env.reset(seed=30177)
                while time.time() < args.end_epoch:
                    action = np.zeros(1, dtype=np.float32) if name == "baseline" else agent.predict(
                        observed, deterministic=True)[0]
                    observed, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        rows[name] = info["lane_result"]
                        output = args.output / f"{label}-{name}.json"
                        output.write_text(json.dumps(env.trace, indent=2) + "\n")
                        break
                if len(rows) < (1 if name == "baseline" else 2):
                    return
            tolerance = {"initial_lateral_m": .035, "initial_progress_m": .10,
                         "initial_heading_deg": .12, "initial_speed_mps": .12}
            start_diff = {name: abs(rows["trained"][name] - rows["baseline"][name]) for name in tolerance}
            rows["paired_start_differences"] = start_diff
            rows["paired_start_valid"] = all(start_diff[name] <= allowed for name, allowed in tolerance.items())
            report["evaluation"][label] = rows
            write(args.output, report)
            print("verified pair", rows, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
