"""Fine-tune a single three-action policy on frozen camera reconstructions in CARLA."""

import argparse
from math import exp, isfinite, log, radians
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from seoul_driving_env.camera_rig import MODEL_Y_2025, policy_camera_names
from seoul_driving_env.electric_vehicle import ElectricConditions

from avlab.carla_env import DT
from avlab.dynamic_carla import MovingHazardEnv
from avlab.lane_steering import SteeringRange
from avlab.metrics import write_json
from avlab.route_control import navigation_steering
from avlab.semantic_world import REGEN_CONTEXT, STEERING_CONTEXT, SemanticDriver, decode_pedals


class PedalActorCritic(ActorCriticPolicy):
    """Use the same bounded mean action as the deployed semantic policy."""

    def __init__(self, *args, steering_limit=1.0, **kwargs):
        self.steering_limit = steering_limit
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())
        if self.steering_limit != 1.0:
            self.action_net.append(SteeringRange(self.steering_limit))


class SemanticRoadEnv(gym.Env):
    def __init__(self, args, driver):
        self.driver = driver
        self.event_ticks = args.episode_ticks
        self.route_seeds = tuple(args.route_seed)
        self.offset = args.offset
        self.heading = args.heading
        self.lateral_penalty = args.lateral_penalty
        self.center_progress_reward = args.center_progress_reward
        self.slow_penalty = args.slow_penalty
        self.aligned_center_reward = args.aligned_center_reward
        self.center_heading_penalty = args.center_heading_penalty
        self.episode = 0
        bounds = np.array([driver.policy.steering_limit, 1.0, 1.0], dtype=np.float32)
        self.action_space = gym.spaces.Box(-bounds, bounds, dtype=np.float32)
        width = driver.policy.head[0].in_features
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (width,), dtype=np.float32)
        # Use the same staging, camera synchronization, and vehicle physics as the benchmark.
        self.sim = MovingHazardEnv(args, "lane")

    def _features(self, observation):
        speed = float(observation["nav"][0])
        if self.frame != self.sim.camera_frame_id:
            self.scene = self.driver.observe(observation["camera"], speed, time_s=self.tick * DT)
            self.frame = self.sim.camera_frame_id
        angle = self.sim.front_wheel_angle_deg()
        self.wheel_angle_min = min(self.wheel_angle_min, angle)
        self.wheel_angle_max = max(self.wheel_angle_max, angle)
        return self.driver.policy_features(*self.scene, speed, steering_angle_deg=angle,
                                           regenerative_decel_mps2=self.sim.regenerative_decel_mps2)[0].cpu().numpy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        route_seed = self.route_seeds[(self.episode // 2) % len(self.route_seeds)]
        sign = -1 if self.episode % 2 == 0 else 1
        offset = sign * self.offset * self.np_random.uniform(0.8, 1.0)
        heading = sign * self.heading * self.np_random.uniform(0.8, 1.0)
        self.episode += 1
        self.sim.lane_start = offset, heading
        self.sim.prepare(route_seed)
        self.driver.reset()
        observation = self.sim.begin_live_images()
        self.sim.event_active = True
        self.initial = {
            "route_seed": route_seed,
            "road_id": self.sim.route.waypoint(self.sim.state["progress"]).road_id,
            "lateral_m": self.sim.state["lateral"],
            "heading_deg": self.sim.staged_lane_heading,
            "camera_alignment": self.sim.first_camera_alignment,
        }
        self.start_progress = self.sim.state["progress"]
        self.max_error = abs(self.initial["lateral_m"])
        self.tick, self.frame = 0, None
        self.reward_sum = 0.0
        self.aligned_ticks = 0
        self.wheel_angle_min, self.wheel_angle_max = float("inf"), -float("inf")
        print(f"Episode {self.episode} start {self.initial}", flush=True)
        return self._features(observation), self.initial

    def step(self, action):
        control = decode_pedals(torch.as_tensor(action), signed=self.driver.signed_pedals).numpy()
        starting_lateral = abs(self.sim.state["lateral"])
        observed_regen = self.sim.regenerative_decel_mps2
        self.driver.remember_action(control)
        observation, reward, terminated, truncated, info = self.sim.step(control)
        info["observed_regenerative_decel_mps2"] = observed_regen
        self.tick += 1
        lateral = abs(self.sim.state["lateral"])
        self.max_error = max(self.max_error, lateral)
        reward -= self.lateral_penalty * lateral
        reward += self.center_progress_reward * (starting_lateral - lateral)
        reward -= self.slow_penalty * max(0.0, 1.0 - self.sim.state["speed"])
        heading_error = abs(self.sim.state["heading_error_rad"])
        centered = max(0.0, 1.0 - lateral / 0.30)
        aligned = max(0.0, 1.0 - heading_error / radians(10))
        moving = min(1.0, self.sim.state["speed"] / 2.0)
        reward += self.aligned_center_reward * centered * aligned * moving
        reward -= self.center_heading_penalty * heading_error * max(0.0, 1.0 - lateral / 0.8)
        self.aligned_ticks += int(lateral <= 0.30 and heading_error <= radians(6) and self.sim.state["speed"] >= 1.0)
        info["training_start"] = (self.initial["road_id"], self.initial["lateral_m"] < 0)
        self.reward_sum += reward
        timed_out = self.tick >= self.event_ticks and not terminated
        features = self._features(observation)
        if terminated or truncated or timed_out:
            info["road_episode"] = {
                **self.initial,
                "outcome": info["outcome"] if not timed_out else "time_limit",
                "reward": self.reward_sum,
                "ticks": self.tick,
                "maximum_lateral_error_m": self.max_error,
                "distance_m": self.sim.state["progress"] - self.start_progress,
                "centered_aligned_moving_ticks": self.aligned_ticks,
                "front_wheel_angle_range_deg": [self.wheel_angle_min, self.wheel_angle_max],
            }
        return features, reward, terminated, truncated or timed_out, info

    def close(self):
        self.sim.close()


class RoadTrainingLog(BaseCallback):
    def __init__(self, save_policy):
        super().__init__()
        self.save_policy = save_policy
        self.rollouts = 0
        self.episodes = []
        self.regen_samples = []
        self.start_ticks = {}

    def _on_rollout_start(self):
        if self.rollouts:
            self.save_policy(self.model, self)

    def _on_step(self):
        for info in self.locals["infos"]:
            self.regen_samples.append(info["observed_regenerative_decel_mps2"])
            road, left = info["training_start"]
            key = f"road_{road}_{'left' if left else 'right'}"
            self.start_ticks[key] = self.start_ticks.get(key, 0) + 1
            if "road_episode" in info:
                episode = info["road_episode"]
                self.episodes.append(episode)
                print(f"Episode result {episode}", flush=True)
        return True

    def _on_rollout_end(self):
        self.rollouts += 1


@torch.inference_mode()
def initialize_steering(driver, captures, regularization=0.05):
    """Fit the steering row to synchronized manual or map-teacher labels."""
    features, targets = [], []
    for path in captures:
        driver.reset()
        with np.load(path, allow_pickle=False) as capture:
            ticks = capture["ticks"]
            if "demonstrated_actions" in capture:
                if (ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer)
                        or np.any(ticks < 0) or np.any(ticks >= len(capture["speed"]))
                        or np.any(np.diff(ticks) <= 0)):
                    raise ValueError(f"Manual camera ticks must index strictly increasing control rows in {path}.")
                if ("camera_names" in capture
                        and tuple(capture["camera_names"]) != policy_camera_names(MODEL_Y_2025)):
                    raise ValueError(f"Manual recording has a different surround camera order in {path}.")
            speeds = capture["speed"][ticks]
            if "measured_speed_mps" in capture:
                speeds = [driver.observed_speed(nav, measured) for nav, measured in
                          zip(speeds, capture["measured_speed_mps"][ticks], strict=True)]
            angles = [None] * len(ticks)
            regeneration = [None] * len(ticks)
            if driver.policy.steering_context:
                if "steering_angle_deg" not in capture:
                    raise ValueError(f"An angle-enabled checkpoint requires measured wheel angles in {path}.")
                angles = capture["steering_angle_deg"][ticks]
            if driver.policy.regen_context:
                if "regenerative_decel_mps2" not in capture:
                    raise ValueError(f"A regeneration-enabled checkpoint requires applied deceleration in {path}.")
                regeneration = capture["regenerative_decel_mps2"][ticks]
            if "demonstrated_actions" in capture:
                actions = capture["demonstrated_actions"]
                if actions.shape != (len(capture["speed"]), 3) or not np.isfinite(actions).all():
                    raise ValueError(f"Manual actions must be a finite three-control row per tick in {path}.")
                targets.append(actions[ticks, 0])
            else:
                targets.append(navigation_steering(capture["nav"][ticks]))
            dt = float(capture["dt_s"])
            for rgb, tick, speed, angle, regen in zip(capture["rgb"], ticks, speeds, angles, regeneration, strict=True):
                scene = driver.observe(rgb, speed, time_s=tick * dt)
                inputs = driver.policy_features(*scene, speed, steering_angle_deg=angle,
                                                regenerative_decel_mps2=regen)
                features.append(driver.policy.head[:2](driver.policy.steering_features(inputs))[0])
                driver.control(*scene, speed, steering_angle_deg=angle, regenerative_decel_mps2=regen)
    if not features:
        raise ValueError("Imitation initialization requires at least one synchronized camera observation.")
    design = torch.stack(features).double()
    design = torch.cat((design, torch.ones_like(design[:, :1])), dim=1)
    scale = driver.policy.steering_limit
    limit = min(.75, scale)
    teacher = torch.from_numpy(np.concatenate(targets)).double().clamp(-limit, limit)
    teacher_logits = (teacher / scale).clamp(-.999999, .999999).atanh()
    steer = driver.policy.head[2]
    weights = torch.cat((steer.weight[0], steer.bias[0:1])).double()
    before = ((design @ weights).tanh() * scale).clamp(-limit, limit)
    gram = design @ design.T
    gram.diagonal().add_(regularization)
    weights += design.T @ torch.linalg.solve(gram, teacher_logits - design @ weights)
    steer.weight[0].copy_(weights[:-1])
    steer.bias[0].copy_(weights[-1])
    after = ((design @ weights).tanh() * scale).clamp(-limit, limit)
    return {
        "frames": len(teacher),
        "steering_mae_before": float((before - teacher).abs().mean()),
        "steering_mae_after": float((after - teacher).abs().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-optimizer", type=Path,
                        help="Restore the PPO actor, critic, and optimizer paired with --checkpoint.")
    parser.add_argument("--imitation", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--route-seed", type=int, action="append", required=True)
    parser.add_argument("--seed", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--episode-ticks", type=int, default=106)
    parser.add_argument("--camera-every", type=int, default=14)
    parser.add_argument("--offset", type=float, default=0.55)
    parser.add_argument("--heading", type=float, default=3.0)
    parser.add_argument("--lateral-penalty", type=float, default=0.1)
    parser.add_argument("--center-progress-reward", type=float, default=0.0)
    parser.add_argument("--slow-penalty", type=float, default=0.0)
    parser.add_argument("--aligned-center-reward", type=float, default=0.0)
    parser.add_argument("--center-heading-penalty", type=float, default=0.0)
    parser.add_argument("--exploration-std", type=float, default=exp(-3.5))
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--electric-vehicle", action="store_true")
    parser.add_argument("--ev-ambient-c", type=float, default=20.0)
    parser.add_argument("--ev-road-c", type=float, default=24.0)
    parser.add_argument("--ev-initial-soc", type=float, default=.70)
    parser.add_argument("--ev-cabin-target-c", type=float, default=22.)
    args = parser.parse_args()
    args.electric_conditions = (ElectricConditions(
        ambient_c=args.ev_ambient_c, road_c=args.ev_road_c, initial_soc=args.ev_initial_soc,
        cabin_target_c=args.ev_cabin_target_c) if args.electric_vehicle else None)
    if args.rollout_steps < 2 or args.steps < args.rollout_steps or args.steps % args.rollout_steps:
        parser.error("--steps must be a positive multiple of --rollout-steps (at least two).")
    if not (0 < args.episode_ticks <= 350 and args.camera_every > 0):
        parser.error("--episode-ticks must be within 1–350 and --camera-every must be positive.")
    if not (0 < args.offset <= 1.10 and 0 < args.heading <= 10
            and isfinite(args.lateral_penalty) and args.lateral_penalty >= 0):
        parser.error("Use a positive offset up to 1.10 m, heading up to 10 degrees, and a nonnegative penalty.")
    reward_weights = (args.center_progress_reward, args.slow_penalty, args.aligned_center_reward, args.center_heading_penalty)
    if any(not isfinite(value) or value < 0 for value in reward_weights):
        parser.error("Recovery reward weights must be finite and nonnegative.")
    if not (0 < args.exploration_std <= 1) or (args.target_kl is not None and not 0 < args.target_kl < 1):
        parser.error("Exploration standard deviation and target KL must be positive and at most one.")
    torch.set_num_threads(1)
    if args.resume_optimizer and args.imitation:
        parser.error("Choose PPO resume or imitation initialization.")
    args.output.mkdir(parents=True, exist_ok=False)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    payload.pop("lane_steering", None)
    payload.pop("lane_angle", None)
    initial_path = args.output / "initial.pt"
    imitation = None
    if args.imitation:
        torch.save(payload, initial_path)
        driver = SemanticDriver(initial_path, "cpu")
        imitation = initialize_steering(driver, args.imitation)
        print(f"Steering initialization {imitation}", flush=True)
    if payload.get("steering_context") is None:
        payload["steering_context"] = STEERING_CONTEXT
        weight = payload["policy"]["head.0.weight"]
        payload["policy"]["head.0.weight"] = torch.nn.functional.pad(weight, (0, 1))
    if payload.get("regen_context") is None:
        payload["regen_context"] = REGEN_CONTEXT
        weight = payload["policy"]["head.0.weight"]
        payload["policy"]["head.0.weight"] = torch.nn.functional.pad(weight, (0, 1))
    torch.save(payload, initial_path)
    if imitation is not None:
        for name in ("head.2.weight", "head.2.bias"):
            payload["policy"][name] = driver.policy.state_dict()[name]
        torch.save(payload, args.output / "imitation.pt")
    driver = SemanticDriver(args.output / "imitation.pt" if imitation is not None else initial_path, "cpu")
    settings = {
        "source": str(args.checkpoint),
        "source_optimizer": str(args.resume_optimizer) if args.resume_optimizer else None,
        "training_routes": args.route_seed,
        "imitation_captures": list(map(str, args.imitation)),
        "imitation": imitation,
        "seed": args.seed,
        "requested_steps": args.steps,
        "rollout_steps": args.rollout_steps,
        "episode_ticks": args.episode_ticks,
        "camera_period_s": DT * args.camera_every,
        "steering_observation": "signed mean of the CARLA front wheel angles in degrees, measured every tick",
        "regeneration_observation": "deceleration from regenerative force applied in the preceding physics tick, in m/s²",
        "max_start_offset_m": args.offset,
        "max_start_heading_deg": args.heading,
        "extra_lateral_penalty_per_m_per_tick": args.lateral_penalty,
        "reward_per_meter_towards_center": args.center_progress_reward,
        "penalty_at_zero_speed": args.slow_penalty,
        "aligned_center_reward": args.aligned_center_reward,
        "center_heading_penalty_per_rad": args.center_heading_penalty,
        "exploration_std": args.exploration_std,
        "target_kl": args.target_kl,
    }
    write_json(args.output / "training.json", settings)
    # Staging options shared with the CARLA dynamic benchmark.
    args.pedestrian_conflict = args.start_stopped = False
    args.pedestrian_release_delay = None
    args.approach_prepare_progress = 33.5
    args.lane_start_offset = args.lane_start_heading = 0.0
    args.capture_only_rendering = True
    env = SemanticRoadEnv(args, driver)
    try:
        batch_size = min(32, args.rollout_steps)
        if args.resume_optimizer:
            options = {"target_kl": args.target_kl} if args.target_kl is not None else {}
            model = PPO.load(args.resume_optimizer, env=env, device="cpu",
                             custom_objects={"policy_class": PedalActorCritic}, seed=args.seed,
                             n_steps=args.rollout_steps, batch_size=batch_size, **options)
            if model.policy.steering_limit != driver.policy.steering_limit:
                raise ValueError("The PPO actor and deployment checkpoint use different steering ranges.")
            for loaded, expected in ((model.policy.mlp_extractor.policy_net[0], driver.policy.head[0]),
                                     (model.policy.action_net[0], driver.policy.head[2])):
                if not (torch.equal(loaded.weight, expected.weight) and torch.equal(loaded.bias, expected.bias)):
                    raise ValueError("The saved PPO actor does not match the deployment checkpoint.")
        else:
            hidden = driver.policy.head[0].out_features
            model = PPO(PedalActorCritic, env, device="cpu", seed=args.seed, n_steps=args.rollout_steps,
                        batch_size=batch_size, n_epochs=4, learning_rate=1e-4, target_kl=args.target_kl,
                        policy_kwargs={"activation_fn": nn.SiLU, "net_arch": {"pi": [hidden], "vf": [96]},
                                       "log_std_init": log(args.exploration_std),
                                       "steering_limit": driver.policy.steering_limit}, verbose=1)
            model.policy.mlp_extractor.policy_net[0].load_state_dict(driver.policy.head[0].state_dict())
            model.policy.action_net[0].load_state_dict(driver.policy.head[2].state_dict())
        starting_steps = model.num_timesteps
        settings.update(starting_steps=starting_steps, starting_exploration_std=model.policy.log_std.detach().exp().tolist(),
                        target_kl=model.target_kl)
        write_json(args.output / "training.json", settings)

        def save_policy(trained, metrics):
            driver.policy.head[0].load_state_dict(trained.policy.mlp_extractor.policy_net[0].state_dict())
            driver.policy.head[2].load_state_dict(trained.policy.action_net[0].state_dict())
            payload["policy"] = driver.policy.state_dict()
            pending = args.output / "ppo.pending.pt"
            torch.save(payload, pending)
            optimizer_pending = args.output / "ppo-optimizer.pending.zip"
            trained.save(optimizer_pending)
            pending.replace(args.output / "ppo.pt")
            optimizer_pending.replace(args.output / "ppo-optimizer.zip")
            write_json(args.output / "training.json", {
                **settings, "trained_steps": trained.num_timesteps, "rollouts": metrics.rollouts,
                "additional_steps": trained.num_timesteps - starting_steps,
                "gradient_updates": trained.logger.name_to_value.get("train/n_updates"),
                "observed_regeneration_range_mps2": [min(metrics.regen_samples), max(metrics.regen_samples)],
                "nonzero_regeneration_observations": sum(value > 0 for value in metrics.regen_samples),
                "episodes": metrics.episodes,
                "ticks_by_start": metrics.start_ticks,
            })

        record = RoadTrainingLog(save_policy)
        model.learn(total_timesteps=args.steps, callback=record, reset_num_timesteps=not args.resume_optimizer)
        save_policy(model, record)
    finally:
        env.close()


if __name__ == "__main__":
    main()
