"""Capture matched RGB and reference data at staged pedestrian crossings."""

import argparse
import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty, Queue

import carla
import numpy as np

from avlab.camera_rig import CAMERA_RIGS, DEPTH_STRIDE, IMAGE_SHAPE, MODEL_Y_2025, configure_fixed_exposure
from avlab.carla_env import CarlaEnv, metric_depth_cm

MOUNTS = tuple(mount for mount in CAMERA_RIGS[MODEL_Y_2025] if mount.exterior)
MAIN = next(mount for mount in MOUNTS if mount.name == "front_main")


@dataclass(frozen=True)
class Stage:
    name: str
    progress_m: float
    lane_half_widths: float
    time_s: float
    speed_mps: float
    prior_brake: float


STAGES = (
    Stage("approach", 38, 1.35, 0.0, 5.1, 0.0),
    Stage("occupied", 42, 0.17, 1.4, 0.12, 0.6),
    Stage("clear", 42, -1.35, 2.8, 0.12, 0.6),
)

TRAINING_STAGES = (
    Stage("far", 34, 1.20, 0.0, 5.1, 0.0),
    Stage("approach", 38, 1.12, 0.75, 5.1, 0.0),
    Stage("entering", 42, 0.76, 1.5, 4.5, 0.0),
    Stage("occupied", 43, 0.17, 2.25, 0.12, 0.6),
    Stage("leaving", 44, -0.68, 3.0, 0.12, 0.6),
    Stage("clear", 44, -1.35, 3.75, 0.12, 0.6),
)

DISTANCE_STAGES = (
    Stage("far", 36, 1.35, 0.0, 5.1, 0.0),
    Stage("approach", 38, 1.28, 0.7, 5.1, 0.0),
    Stage("entering", 40, 0.90, 1.4, 4.5, 0.0),
    Stage("occupied", 42, 0.17, 2.1, 0.12, 0.6),
    Stage("leaving", 42, -0.86, 2.8, 0.12, 0.6),
    Stage("clear", 42, -1.30, 3.5, 0.12, 0.6),
)


def place(env, stage):
    ego = env.route.waypoint(stage.progress_m).transform
    ego.location.z += 0.35
    crossing = env.route.waypoint(51)
    pedestrian = crossing.transform
    lateral = stage.lane_half_widths * crossing.lane_width / 2
    right = pedestrian.get_right_vector()
    pedestrian.location.x += right.x * lateral
    pedestrian.location.y += right.y * lateral
    # Raise the staged walker root slightly above the road waypoint.
    pedestrian.location.z += 0.18
    pedestrian.rotation.yaw -= 90
    env.ego.set_transform(ego)
    env.hazard.set_transform(pedestrian)
    ego_position = env.route.project(ego.location)
    walker_position = env.route.project(pedestrian.location)
    return ego, pedestrian, {
        **asdict(stage), "road_id": crossing.road_id, "lane_id": crossing.lane_id,
        "lane_width_m": crossing.lane_width, "walker_progress_m": walker_position[0],
        "walker_lane_offset_m": walker_position[1], "ego_route_progress_m": ego_position[0],
        "route_gap_m": walker_position[0] - ego_position[0],
    }


def attach_group(env, requests, sensors, *, fixed_exposure=False):
    library = env.world.get_blueprint_library()
    for modality, mount in requests:
        bp = library.find(f"sensor.camera.{modality}")
        bp.set_attribute("image_size_x", str(IMAGE_SHAPE[1]))
        bp.set_attribute("image_size_y", str(IMAGE_SHAPE[0]))
        bp.set_attribute("fov", str(mount.fov))
        bp.set_attribute("sensor_tick", "0.15")
        if modality == "rgb":
            bp.set_attribute("motion_blur_intensity", "0.0")
            if fixed_exposure:
                configure_fixed_exposure(bp)
        pose = carla.Transform(carla.Location(x=mount.x, y=mount.y, z=mount.z),
                               carla.Rotation(pitch=mount.pitch, yaw=mount.yaw))
        actor = env.world.spawn_actor(bp, pose, attach_to=env.ego)
        queue = Queue()
        sensors.append((actor, queue))
        actor.listen(queue.put_nowait)


def read_group(env, sensors, earliest, *, check=None):
    packets = [{} for _ in sensors]
    for _ in range(10):
        env.world.tick()
        for (_, queue), frames in zip(sensors, packets, strict=True):
            while True:
                try:
                    packet = queue.get(timeout=0.12)
                except Empty:
                    break
                if packet.frame >= earliest:
                    frames[packet.frame] = packet
        common = set.intersection(*(set(frames) for frames in packets))
        if common:
            frame = max(common)
            packets_at_frame = [frames[frame] for frames in packets]
            if check is not None and not check(packets_at_frame):
                continue
            # CARLA exposes a view of packet-owned memory. Copy before releasing the packets.
            pixels = [np.frombuffer(packet.raw_data, dtype=np.uint8).reshape(*IMAGE_SHAPE[:2], 4).copy()
                      for packet in packets_at_frame]
            return frame, pixels
    raise RuntimeError(f"No shared frame after {earliest}: {[list(frames) for frames in packets]}")


def collect_group(env, seed, requests, stages=STAGES):
    sensors = []
    try:
        attach_group(env, requests, sensors)
        observations = []
        for stage in stages:
            ego, pedestrian, metadata = place(env, stage)
            earliest = env.world.tick()
            frame, data = read_group(env, sensors, earliest + 1)
            if (env.ego.get_location().distance(ego.location) > 0.02
                    or env.hazard.get_location().distance(pedestrian.location) > 0.02):
                raise RuntimeError("An actor moved during the reference capture.")
            observations.append((frame, data, metadata))
            print(f"seed={seed} stage={stage.name} sensors={len(sensors)} frame={frame}", flush=True)
        return observations
    finally:
        for actor, _ in reversed(sensors):
            with suppress(RuntimeError):
                actor.stop()
                actor.destroy()


def collect_seed(env, seed, output, *, front_training=False, distance_training=False):
    env.reset(seed=seed)
    env.ego.set_simulate_physics(False)
    env.hazard.set_simulate_physics(False)
    settings = env.world.get_settings()
    settings.no_rendering_mode = False
    env.world.apply_settings(settings)
    try:
        first = tuple(("rgb", mount) for mount in MOUNTS[:4])
        second = tuple(("rgb", mount) for mount in MOUNTS[4:])
        reference = (("depth", MAIN), ("semantic_segmentation", MAIN))
        if front_training:
            requests = (("rgb", MAIN), *reference)
            stages = DISTANCE_STAGES if distance_training else TRAINING_STAGES
            for frame, (rgb, depth, tags), metadata in collect_group(env, seed, requests, stages):
                mask = tags[:, :, 2] == int(carla.CityObjectLabel.Pedestrians)
                print(f'seed={seed} stage={metadata["name"]} reference_pixels={mask.sum()}', flush=True)
                np.savez_compressed(output / f'{seed}-{metadata["name"]}.npz', rgb=rgb[:, :, 2::-1],
                                    reference_depth_cm=metric_depth_cm(depth), pedestrian_mask=mask,
                                    metadata=json.dumps({**metadata, "seed": seed, "frame": frame, "camera": MAIN.name}))
            return
        front_group = collect_group(env, seed, first + reference)
        for _, data, metadata in front_group:
            mask = data[-1][::DEPTH_STRIDE, ::DEPTH_STRIDE, 2] == int(carla.CityObjectLabel.Pedestrians)
            print(f'seed={seed} stage={metadata["name"]} reference_pixels={mask.sum()}', flush=True)
            if not mask.any():
                raise RuntimeError(f'seed={seed} stage={metadata["name"]}: pedestrian is outside the reference mask.')
        surround_group = collect_group(env, seed, second)
        for (first_frame, first_data, metadata), (second_frame, second_data, _) in zip(front_group, surround_group,
                                                                                     strict=True):
            depth, tags = first_data[-2:]
            mask = tags[::DEPTH_STRIDE, ::DEPTH_STRIDE, 2] == int(carla.CityObjectLabel.Pedestrians)
            images = np.stack([frame[:, :, 2::-1] for frame in first_data[:-2] + second_data])
            np.savez_compressed(output / f'{seed}-{metadata["name"]}.npz', rgb=images,
                                reference_depth_cm=metric_depth_cm(depth), pedestrian_mask=mask,
                                metadata=json.dumps({**metadata, "seed": seed, "frames": [first_frame, second_frame],
                                                     "camera_names": [mount.name for mount in MOUNTS]}))
    finally:
        settings.no_rendering_mode = True
        with suppress(RuntimeError):
            env.world.apply_settings(settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--front-training", action="store_true", help="Capture native front-main supervision only.")
    parser.add_argument("--distance-training", action="store_true", help="Add 12–16 m approach scenes to front labels.")
    args = parser.parse_args()
    if args.distance_training and not args.front_training:
        parser.error("--distance-training requires --front-training.")
    args.output.mkdir(parents=True, exist_ok=True)
    env = CarlaEnv("Town04", "pedestrian", port=args.port, longitudinal_control="pedals")
    try:
        for seed in args.seeds:
            collect_seed(env, seed, args.output, front_training=args.front_training,
                         distance_training=args.distance_training)
    finally:
        env.close()


if __name__ == "__main__":
    main()
