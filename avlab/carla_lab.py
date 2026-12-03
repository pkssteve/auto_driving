import argparse
import subprocess
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from avlab.camera_rig import CAMERA_RIGS, IMAGE_SHAPE, MODEL_Y_2025, SINGLE_CAMERA
from avlab.carla_env import DT, SCENARIOS, CarlaEnv, speed_action
from avlab.longitudinal import ACTUATION_FIELDS, CONTROL_MODES
from avlab.metrics import summarize, write_json
from avlab.pedal_learning import imitate_pedals
from avlab.route_control import STOP_GAP_SCALE, navigation_steering, stop_speed_limit
from avlab.semantic_world import SemanticDriver, semantic_metadata, train_semantic_world
from avlab.surround import WorldDriver, diagnose_world, train_world, world_metadata
from avlab.vision import ResidualPolicyEnv, camera_features, fit_camera, load_camera
from avlab.world_view import overhead_view, third_person_view


def environment(args, camera, rig=None):
    selected = args.camera_rig or rig or SINGLE_CAMERA
    if rig is not None and selected != rig:
        raise ValueError(f"Camera checkpoint expects rig {rig}, got {selected}.")
    return CarlaEnv(args.town, args.scenario, camera, args.host, args.port, args.horizon,
                    args.randomize, camera_rig=selected, depth_supervision=getattr(args, "depth_supervision", False),
                    camera_every=getattr(args, "camera_every", 1), longitudinal_control=args.longitudinal_control,
                    semantic_supervision=getattr(args, "semantic_supervision", False),
                    friction_force_gain=getattr(args, "friction_force_gain", None))


def save_video(path, frames, fps=round(1 / DT)):
    height, width, _ = frames[0].shape
    command = [
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps),
        "-i", "-", "-an", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            with process.stdin as stream:
                for frame in frames:
                    stream.write(frame.tobytes())
        except BrokenPipeError:
            pass
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def camera_grid(frames):
    height, width, _ = IMAGE_SHAPE
    columns = 3
    rows = (len(frames) + columns - 1) // columns
    grid = Image.new("RGB", (columns * width, rows * height))
    labels = ImageDraw.Draw(grid)
    for index, (name, frame) in enumerate(frames.items()):
        row, column = divmod(index, columns)
        x, y = column * width, row * height
        grid.paste(Image.fromarray(frame), (x, y))
        labels.rectangle((x, y, x + width - 1, y + 14), fill=(22, 22, 22))
        labels.text((x + 4, y + 1), name.replace("_", " "), fill="white")
    return np.asarray(grid)


def run(args):
    recording = args.command == "collect"
    depth_supervision = recording and args.depth_supervision
    semantic_supervision = recording and args.semantic_supervision
    camera = recording or args.rgb or args.video or args.mode in ("camera", "residual", "world", "semantic-world")
    net = load_camera(args.camera_model, args.device) if args.camera_model else None
    model = PPO.load(args.model, device="cpu") if args.model else None
    driver = WorldDriver(args.world_model, args.device, args.hazard_model) if args.mode == "world" else None
    semantic_driver = SemanticDriver(args.semantic_model, args.device) if args.mode == "semantic-world" else None
    route_control = driver is not None and args.world_steering == "route"
    mapped_stop = driver is not None and driver.mapped_stop_envelope
    rig = MODEL_Y_2025 if driver or semantic_driver or depth_supervision else SINGLE_CAMERA if net is not None else None
    args.output.mkdir(parents=True, exist_ok=False)
    base = environment(args, camera, rig)
    env = ResidualPolicyEnv(base, net) if args.mode == "residual" else base
    episodes, all_latencies = [], []
    started = perf_counter()
    try:
        if model is not None and model.action_space != env.action_space:
            raise ValueError("Policy action space does not match the selected longitudinal control mode.")
        if camera:
            write_json(args.output / "camera-rig.json", {
                "rig": base.camera_rig, "image_shape": IMAGE_SHAPE, "frame_interval_seconds": DT * base.camera_every,
                "policy_cameras": base.policy_cameras, "mounts": [asdict(mount) for mount in base.mounts],
                "depth_supervision": depth_supervision, "camera_every_physics_ticks": base.camera_every,
                "semantic_supervision": semantic_supervision,
            })
        for seed in range(args.seed, args.seed + args.episodes):
            obs, reset_info = env.reset(seed=seed)
            if semantic_driver is not None:
                semantic_driver.reset()
            images, nav, actions, latencies = [], [], [], []
            reconstruction_latencies = []
            depth_frames = []
            semantics = []
            actuator_samples = []
            video_frames = []
            reward_sum = 0.0
            accelerator_ticks, regenerative_ticks, friction_ticks, blended_ticks = 0, 0, 0, 0
            max_lateral_error = abs(base.state["lateral"])
            max_speed = base.state["speed"]
            simultaneous_pedal_requests = 0
            if camera and not (args.output / "front.png").exists():
                front = base.camera_frames[base.policy_cameras[0]]
                Image.fromarray(front).save(args.output / "front.png")
                if base.camera_rig != SINGLE_CAMERA:
                    Image.fromarray(camera_grid(base.camera_frames)).save(args.output / "cameras.png")
            for step in range(1, args.horizon + 1):
                fresh_frame = (step - 1) % base.camera_every == 0
                if semantic_driver is not None:
                    start = perf_counter()
                    wheel_angle = base.front_wheel_angle_deg() if semantic_driver.policy.steering_context else None
                    speed = semantic_driver.observed_speed(obs["nav"][0], base.state["speed"])
                    if fresh_frame:
                        action, volume, semantic_volume = semantic_driver(obs["camera"], speed,
                                                                          time_s=(step - 1) * DT,
                                                                          steering_angle_deg=wheel_angle,
                                                                          regenerative_decel_mps2=base.regenerative_decel_mps2)
                        reconstruction_latencies.append((perf_counter() - start) * 1000)
                    else:
                        action = semantic_driver.control(volume, semantic_volume, speed,
                                                         steering_angle_deg=wheel_angle,
                                                         regenerative_decel_mps2=base.regenerative_decel_mps2)
                    latencies.append((perf_counter() - start) * 1000)
                elif driver is None or fresh_frame:
                    start = perf_counter()
                    if model is not None:
                        action, _ = model.predict(obs, deterministic=True)
                    elif driver is not None:
                        action, volume = driver(obs)
                    elif args.mode == "camera":
                        action = camera_features(net, obs)[-2:]
                    else:
                        action = base.teacher_action()
                    encoder_time = env.encoder_latency_ms if args.mode == "residual" else 0.0
                    latencies.append((perf_counter() - start) * 1000 + encoder_time)
                if route_control:
                    action[0] = navigation_steering(obs["nav"])
                if args.video and fresh_frame:
                    if base.camera_rig == SINGLE_CAMERA:
                        video_frames.append(base.camera_frames[base.policy_cameras[0]])
                    else:
                        views = camera_grid(base.camera_frames)
                        if driver is not None or semantic_driver is not None:
                            reconstructed = volume.cpu().numpy()
                            labels = semantic_volume.cpu().numpy() if semantic_driver is not None else None
                            first = seed == args.seed and step == 1
                            if first or args.world_view != "third-person":
                                overhead = overhead_view(reconstructed, labels)
                            if first or args.world_view != "overhead":
                                third_person = third_person_view(reconstructed, labels)
                            if first:
                                overhead.save(args.output / "world.png")
                                third_person.save(args.output / "world-third-person.png")
                                np.save(args.output / "world.npy", reconstructed, allow_pickle=False)
                                if labels is not None:
                                    np.save(args.output / "semantics.npy", labels, allow_pickle=False)
                                write_json(args.output / "world-frame.json", {
                                    **(semantic_metadata() if labels is not None else world_metadata()),
                                    "frame": base.camera_frame_id, "seed": seed,
                                    "surface_voxels": int(np.count_nonzero(reconstructed == 1)),
                                    "sampled_free_voxels": int(np.count_nonzero(reconstructed == -1)),
                                })
                            panels = [views]
                            if args.world_view != "third-person":
                                panels.append(np.asarray(overhead))
                            if args.world_view != "overhead":
                                panels.append(np.asarray(third_person))
                            views = np.concatenate(panels, axis=1)
                        video_frames.append(views)
                record_sample = recording and (step - 1) % args.record_every == 0
                if record_sample:
                    images.append(obs["camera"])
                    nav.append(obs["nav"])
                    actions.append(action)
                    if depth_supervision:
                        depth_frames.append(base.depth_frames)
                    if semantic_supervision:
                        semantics.append(base.semantic_frames)
                controls = action
                if mapped_stop:
                    controls = action.copy()
                    controls[1] = min(controls[1], speed_action(stop_speed_limit(obs["nav"][2] * STOP_GAP_SCALE)))
                if args.longitudinal_control == "pedals":
                    simultaneous_pedal_requests += int(controls[1] > 0 and controls[2] > 0)
                obs, reward, done, truncated, info = env.step(controls)
                actuation = info["actuation"]
                accelerator_ticks += actuation["accelerator"] > 0
                regenerative = actuation["regenerative_decel_mps2"] > 0
                friction = actuation["friction_brake"] > 0
                regenerative_ticks += regenerative
                friction_ticks += friction
                blended_ticks += regenerative and friction
                if record_sample and args.longitudinal_control != "legacy":
                    actuator_samples.append([actuation[field] for field in ACTUATION_FIELDS])
                reward_sum += reward
                max_lateral_error = max(max_lateral_error, abs(base.state["lateral"]))
                max_speed = max(max_speed, info["speed_mps"])
                if done or truncated:
                    break
            data = {
                "seed": seed, "scenario": reset_info["scenario"], "outcome": info["outcome"],
                "success": info["success"], "completion": float(info["completion"]),
                "reward": reward_sum, "steps": step, "stop_held": info["stop_held"],
                "max_lateral_error_m": max_lateral_error,
                "max_speed_mps": max_speed,
                "regenerative_brake_ticks": regenerative_ticks, "friction_brake_ticks": friction_ticks,
                "accelerator_ticks": accelerator_ticks,
                "blended_brake_ticks": blended_ticks,
                "simultaneous_pedal_requests": simultaneous_pedal_requests,
                "action_latency_p95_ms": float(np.percentile(latencies, 95)),
            }
            keep_recording = recording and (info["success"] or semantic_supervision)
            if recording:
                data["collected_frames"] = len(images) if keep_recording else 0
            if semantic_driver is not None:
                data["reconstructed_frames"] = len(reconstruction_latencies)
                data["reconstruction_and_action_p95_ms"] = float(np.percentile(reconstruction_latencies, 95))
            episodes.append(data)
            all_latencies.extend(latencies)
            if args.video:
                save_video(args.output / f"seed-{seed:06}.mp4", video_frames, 1 / (DT * base.camera_every))
            if keep_recording:
                export = args.output / f"seed-{seed:06}"
                staging = args.output / f".seed-{seed:06}"
                staging.mkdir()
                for key, values in zip(("camera", "nav", "action"), (images, nav, actions)):
                    np.save(staging / f"{key}.npy", values, allow_pickle=False)
                if depth_supervision:
                    np.save(staging / "depth_cm.npy", depth_frames, allow_pickle=False)
                if semantic_supervision:
                    np.save(staging / "semantic.npy", semantics, allow_pickle=False)
                if actuator_samples:
                    np.save(staging / "actuation.npy", np.asarray(actuator_samples, dtype=np.float32), allow_pickle=False)
                staging.rename(export)
            print(data, flush=True)
            by_scenario = defaultdict(list)
            for episode in episodes:
                by_scenario[episode["scenario"]].append(episode)
            write_json(args.output / "report.json", {
                "simulator": "CARLA 0.9.15", "town": args.town, "policy": args.mode,
                "rgb": camera, "camera_model": str(args.camera_model) if args.camera_model else None,
                "camera_rig": base.camera_rig if camera else None,
                "camera_every_physics_ticks": base.camera_every if camera else None,
                "world_model": str(args.world_model) if driver is not None else None,
                "semantic_model": str(args.semantic_model) if semantic_driver is not None else None,
                "semantic_policy_inputs": (semantic_metadata()["policy_inputs"]
                                           + (("front_wheel_angle_deg",) if semantic_driver.policy.steering_context else ())
                                           + (("camera_road_surface",) if semantic_driver.policy.road_context else ())
                                           + (("regenerative_decel_mps2",) if semantic_driver.policy.regen_context else ())
                                           + (("camera_lane_pose",) if semantic_driver.policy.lane_pose_context else ())
                                           if semantic_driver is not None else None),
                "semantic_motion_context": semantic_driver.policy.motion_context if semantic_driver is not None else None,
                "semantic_yield_history": semantic_driver.policy.yield_history if semantic_driver is not None else None,
                "hazard_model": str(args.hazard_model) if driver is not None and args.hazard_model else None,
                "world_steering": args.world_steering if driver is not None else None,
                "mapped_stop_envelope": mapped_stop,
                "longitudinal_control": args.longitudinal_control,
                "friction_force_gain_mps2": base.friction_force_gain,
                "actuation_fields": ACTUATION_FIELDS if recording and args.longitudinal_control != "legacy" else None,
                "randomized_vehicle_and_weather": args.randomize,
                "model": str(args.model) if args.model else None,
                "recording": recording, "summary": summarize(episodes),
                "by_scenario": {name: summarize(rows) for name, rows in by_scenario.items()},
                "wall_seconds": perf_counter() - started,
                "action_latency_p95_ms": float(np.percentile(all_latencies, 95)),
                "results": episodes,
            })
    finally:
        env.close()


def train_ppo(args):
    net = load_camera(args.camera_model, args.device) if args.camera_model else None
    args.output.mkdir(parents=True, exist_ok=False)
    base = environment(args, net is not None, SINGLE_CAMERA if net is not None else None)
    env = ResidualPolicyEnv(base, net) if net is not None else base
    settings = {
        "mode": "residual" if net is not None else "state", "town": args.town,
        "scenario": args.scenario, "seed": args.seed, "horizon": args.horizon, "steps": args.steps,
        "rollout_steps": args.rollout_steps,
        "camera_model": str(args.camera_model) if args.camera_model else None,
        "camera_rig": base.camera_rig if net is not None else None,
        "resume": str(args.resume) if args.resume else None,
        "randomized_vehicle_and_weather": args.randomize,
        "longitudinal_control": args.longitudinal_control,
        "friction_force_gain_mps2": base.friction_force_gain,
    }
    write_json(args.output / "training.json", settings)
    try:
        warm_start = args.teacher_episodes > 0
        model = PPO.load(args.resume, env=env, device="cpu") if args.resume else PPO(
            "MlpPolicy", env, n_steps=args.rollout_steps, batch_size=min(128, args.rollout_steps),
            seed=args.seed, device="cpu", verbose=1, learning_rate=1e-4 if warm_start else 3e-4,
            policy_kwargs={"log_std_init": -3.5} if warm_start else None,
        )
        if warm_start:
            settings["imitation"] = imitate_pedals(model, base, args.teacher_episodes, args.imitation_epochs, args.seed)
            model.save(args.output / "imitation")
            write_json(args.output / "training.json", settings)
        callback = CheckpointCallback(
            save_freq=5120, save_path=args.output / "checkpoints", name_prefix="ppo",
        )
        model.learn(total_timesteps=args.steps, callback=callback, reset_num_timesteps=args.resume is None)
        model.save(args.output / "ppo")
        write_json(args.output / "training.json", {**settings, "trained_timesteps": model.num_timesteps})
    finally:
        env.close()


def main():
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description="CARLA road-driving and camera-policy experiments")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("collect", "eval", "train-ppo"):
        sub = commands.add_parser(name)
        sub.add_argument("--town", default="Town04")
        sub.add_argument("--scenario", choices=(*SCENARIOS, "mixed"), default="mixed")
        sub.add_argument("--host", default="127.0.0.1")
        sub.add_argument("--port", type=int, default=2000)
        sub.add_argument("--horizon", type=int, default=600)
        sub.add_argument("--seed", type=int, default=1000 if name != "eval" else 2000)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sub.add_argument("--camera-model", type=Path)
        sub.add_argument("--camera-rig", choices=CAMERA_RIGS)
        sub.add_argument("--randomize", action="store_true")
        sub.add_argument("--longitudinal-control", choices=CONTROL_MODES, default="legacy")
        sub.add_argument("--friction-force-gain", type=float,
                         help="Use an experimental continuous friction force in m/s² at full brake input.")
        if name == "train-ppo":
            sub.set_defaults(func=train_ppo)
            sub.add_argument("--steps", type=int, default=10240)
            sub.add_argument("--rollout-steps", type=int, default=1024)
            sub.add_argument("--resume", type=Path)
            sub.add_argument("--teacher-episodes", type=int, default=0)
            sub.add_argument("--imitation-epochs", type=int, default=35)
        else:
            sub.set_defaults(func=run, mode="teacher", rgb=False, video=False, model=None)
            sub.add_argument("--episodes", type=int, default=5)
            sub.add_argument("--camera-every", type=int, default=1)
            if name == "collect":
                sub.add_argument("--record-every", type=int, default=1)
                sub.add_argument("--depth-supervision", action="store_true")
                sub.add_argument("--semantic-supervision", action="store_true")
            if name == "eval":
                sub.add_argument("--mode", choices=("teacher", "state", "camera", "residual", "world", "semantic-world"),
                                 default="teacher")
                sub.add_argument("--rgb", action="store_true")
                sub.add_argument("--video", action="store_true")
                sub.add_argument("--model", type=Path)
                sub.add_argument("--world-model", type=Path)
                sub.add_argument("--semantic-model", type=Path)
                sub.add_argument("--hazard-model", type=Path)
                sub.add_argument("--world-steering", choices=("learned", "route"), default="learned")
                sub.add_argument("--world-view", choices=("overhead", "third-person", "both"), default="both")
    bc = commands.add_parser("train-camera")
    bc.set_defaults(func=fit_camera)
    bc.add_argument("--train", type=Path, required=True)
    bc.add_argument("--validation", type=Path, required=True)
    bc.add_argument("--output", type=Path, required=True)
    bc.add_argument("--seed", type=int, default=1000)
    bc.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    bc.add_argument("--epochs", type=int, default=10)
    bc.add_argument("--batch", type=int, default=32)
    world = commands.add_parser("train-world")
    world.set_defaults(func=train_world)
    world.add_argument("--train", type=Path, required=True)
    world.add_argument("--validation", type=Path, required=True)
    world.add_argument("--output", type=Path, required=True)
    world.add_argument("--seed", type=int, default=3000)
    world.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    world.add_argument("--depth-epochs", type=int, default=5)
    world.add_argument("--policy-epochs", type=int, default=10)
    world.add_argument("--batch", type=int, default=12)
    world.add_argument("--initialize-braking-from", type=Path)
    world.add_argument("--threads", type=int, default=1)
    semantic_world = commands.add_parser("train-semantic-world")
    semantic_world.set_defaults(func=train_semantic_world)
    for name in ("train", "validation", "output", "depth-model"):
        semantic_world.add_argument(f"--{name}", type=Path, required=True)
    semantic_world.add_argument("--label-train", type=Path)
    semantic_world.add_argument("--label-validation", type=Path)
    semantic_world.add_argument("--initialize-from", type=Path)
    semantic_world.add_argument("--seed", type=int, default=31000)
    semantic_world.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    semantic_world.add_argument("--semantic-epochs", type=int, default=12)
    semantic_world.add_argument("--policy-epochs", type=int, default=20)
    semantic_world.add_argument("--batch", type=int, default=8)
    semantic_world.add_argument("--threads", type=int, default=2)
    diagnostic = commands.add_parser("diagnose-world")
    diagnostic.set_defaults(func=diagnose_world)
    diagnostic.add_argument("--dataset", type=Path, required=True)
    diagnostic.add_argument("--world-model", type=Path, required=True)
    diagnostic.add_argument("--output", type=Path, required=True)
    diagnostic.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    diagnostic.add_argument("--batch", type=int, default=12)
    args = cli.parse_args()
    for name in ("horizon", "episodes", "steps", "epochs", "batch", "record_every", "camera_every",
                 "depth_epochs", "policy_epochs", "semantic_epochs", "threads"):
        if hasattr(args, name) and getattr(args, name) < 1:
            cli.error(f"--{name.replace('_', '-')} must be positive.")
    if getattr(args, "friction_force_gain", None) is not None and (args.longitudinal_control != "pedals"
            or not np.isfinite(args.friction_force_gain) or args.friction_force_gain <= 0.):
        cli.error("--friction-force-gain needs direct pedals and a finite, positive gain.")
    if args.command == "eval":
        if bool(args.model) != (args.mode in ("state", "residual")):
            cli.error("--model is required for state and residual evaluation only.")
        if bool(args.camera_model) != (args.mode in ("camera", "residual")):
            cli.error("--camera-model is required for camera and residual evaluation only.")
        if bool(args.world_model) != (args.mode == "world"):
            cli.error("--world-model is required for reconstructed world evaluation only.")
        if bool(args.semantic_model) != (args.mode == "semantic-world"):
            cli.error("--semantic-model is required for semantic-world evaluation only.")
        if args.mode == "semantic-world" and args.longitudinal_control != "pedals":
            cli.error("Semantic-world policies require --longitudinal-control pedals.")
        if args.hazard_model and args.mode != "world":
            cli.error("--hazard-model requires reconstructed world evaluation.")
        if args.world_steering == "route" and args.mode != "world":
            cli.error("--world-steering is only available for reconstructed world evaluation.")
        if (args.rgb or args.video) and args.mode == "state":
            cli.error("The state policy expects the state observation.")
        if args.camera_every != 1 and args.mode not in ("teacher", "world", "semantic-world"):
            cli.error("Sparse camera ticks are supported for teacher and reconstructed world evaluation.")
        if args.longitudinal_control == "pedals" and args.mode not in ("state", "teacher", "semantic-world"):
            cli.error("Direct pedals require a three-action state or semantic-world policy, or the teacher.")
    if args.command == "collect" and args.camera_model:
        cli.error("Collection uses the rules-based teacher.")
    if args.command == "collect" and args.record_every % args.camera_every:
        cli.error("--record-every must be a multiple of --camera-every.")
    if args.command == "collect" and args.semantic_supervision and not args.depth_supervision:
        cli.error("--semantic-supervision requires --depth-supervision.")
    if args.command == "collect" and args.longitudinal_control == "pedals" and not args.semantic_supervision:
        cli.error("Use one-pedal collection to record pedal commands alongside the existing speed targets.")
    if args.command == "train-ppo" and args.rollout_steps < 2:
        cli.error("--rollout-steps must be at least 2.")
    if args.command == "train-ppo" and args.longitudinal_control == "pedals" and args.camera_model:
        cli.error("Direct pedal PPO is supported by the state environment.")
    if args.command == "train-ppo":
        if args.teacher_episodes < 0 or args.imitation_epochs < 1:
            cli.error("Teacher episodes must be nonnegative and imitation epochs must be positive.")
        if args.teacher_episodes and (args.longitudinal_control != "pedals" or args.resume):
            cli.error("Teacher initialization requires a new direct-pedal state policy.")
    if args.command == "train-world":
        torch.set_num_threads(args.threads)
    args.func(args)


if __name__ == "__main__":
    main()
