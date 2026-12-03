"""Capture aligned native RGB resolutions and metric depth at a staged CARLA pose."""

import argparse
from contextlib import suppress
from math import asin, atan2, degrees
import os
from pathlib import Path
from queue import Empty, Queue

import carla
import numpy as np

from avlab.camera_rig import CAMERA_RIGS, IMAGE_SHAPE, MODEL_Y_2025, configure_fixed_exposure
from avlab.carla_env import metric_depth_cm


def pose_from_capture(capture, tick):
    with np.load(capture, allow_pickle=False) as raw:
        index, = np.flatnonzero(raw["ticks"] == tick)
        x, y, z, pitch, yaw, roll = map(float, raw["ego_transform_xyz_pitch_yaw_roll"][index])
    return carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch, yaw, roll))


def camera_transform(vehicle_pose, mount):
    relative = carla.Transform(carla.Location(mount.x, mount.y, mount.z), carla.Rotation(mount.pitch, mount.yaw))
    matrix = np.asarray(vehicle_pose.get_matrix()) @ np.asarray(relative.get_matrix())
    location = carla.Location(*map(float, matrix[:3, 3]))
    pitch = degrees(asin(float(np.clip(matrix[2, 0], -1., 1.))))
    yaw = degrees(atan2(matrix[1, 0], matrix[0, 0]))
    roll = degrees(atan2(-matrix[2, 1], matrix[2, 2]))
    return carla.Transform(location, carla.Rotation(pitch, yaw, roll))


def spawn_sensors(world, pose, factor, output, *, paired_native, front_reference):
    height, width = IMAGE_SHAPE[:2]
    rig = [mount for mount in CAMERA_RIGS[MODEL_Y_2025] if mount.exterior]
    if front_reference:
        rig = [mount for mount in rig if mount.name in ("front_wide", "front_main", "front_bumper")]
    blueprints = world.get_blueprint_library()
    groups = (("standard", "rgb", 1), ("dense", "rgb", factor), ("depth", "depth", factor)) if paired_native else (
        ("dense", "rgb", factor),
    )
    if front_reference:
        groups = (("dense", "rgb", factor), ("depth", "depth", factor))
    for mode, kind, scale in groups:
        for mount in rig:
            blueprint = blueprints.find(f"sensor.camera.{kind}")
            for name, value in (("image_size_x", width*scale), ("image_size_y", height*scale), ("fov", mount.fov)):
                blueprint.set_attribute(name, str(value))
            if kind == "rgb":
                configure_fixed_exposure(blueprint)
                blueprint.set_attribute("motion_blur_intensity", "0.0")
            transform = camera_transform(pose, mount)
            stream = Queue()
            actor = world.spawn_actor(blueprint, transform)
            output[(mode, mount.name)] = actor, stream
            actor.listen(stream.put)
        print(f"Attached {len(rig)} {mode} sensors at {width*scale}x{height*scale}.", flush=True)
    return rig


def collect(sensors, frame):
    received = {}
    for key, (_, queue) in sensors.items():
        while True:
            try:
                result = queue.get(timeout=15)
            except Empty:
                raise RuntimeError(f"Missing synchronized camera frame {frame} from {key}") from None
            if result.frame >= frame:
                break
        if result.frame != frame:
            raise RuntimeError(f"Unaligned camera frame from {key}: {result.frame} != {frame}")
        bgra = np.frombuffer(result.raw_data, dtype=np.uint8).reshape(result.height, result.width, 4)
        received[key] = metric_depth_cm(bgra, stride=1) if key[0] == "depth" else bgra[..., 2::-1].copy()
    return received


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--pose-capture", type=Path)
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--tick", type=int, default=35)
    parser.add_argument("--factor", type=int, choices=(2, 3), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense-rgb-only", action="store_true",
                      help="Capture eight native dense RGB views and construct the comparison baseline by area downsampling.")
    mode.add_argument("--front-reference", action="store_true",
                      help="Capture synchronized RGB and reference depth from the three forward-facing cameras.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(120)
    cache = Path(os.environ.get("AV_CARLA_CACHE", ".runtime/carla-cache")).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if not client.set_files_base_folder(str(cache)):
        raise RuntimeError(f"Cannot set the CARLA client cache to {cache}")
    world = client.get_world()
    print(f"Initial map is {world.get_map().name}.", flush=True)
    original = world.get_settings()
    original_weather = world.get_weather()
    sensors, objects = {}, []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        if world.get_map().name.rsplit("/", 1)[-1] != args.town:
            world = client.load_world(args.town, reset_settings=False)
        print(f"Capture map is {world.get_map().name}.", flush=True)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        library = world.get_blueprint_library()
        road = world.get_map()
        if args.pose_capture is not None:
            pose = pose_from_capture(args.pose_capture, args.tick)
        else:
            sites = road.get_spawn_points()
            if not 0 <= args.spawn_index < len(sites):
                raise ValueError(f"The map has {len(sites)} spawn points.")
            pose = sites[args.spawn_index]
            pose.location.z = road.get_waypoint(pose.location).transform.location.z + 0.12
        staged = []
        for kind, offset in (("walker", carla.Location(8.5, 0.5, 0)), ("vehicle", carla.Location(17, -2.8, 0))):
            site = offset
            pose.transform(site)
            waypoint = road.get_waypoint(site, project_to_road=True)
            site.z = waypoint.transform.location.z + (0.30 if kind == "walker" else 0.42)
            library_name = "walker.pedestrian.*" if kind == "walker" else "vehicle.audi.tt"
            candidate = sorted(library.filter(library_name), key=lambda blueprint: blueprint.id)[0]
            orientation = carla.Rotation(yaw=pose.rotation.yaw + (90 if kind == "walker" else 0))
            actor = world.try_spawn_actor(candidate, carla.Transform(site, orientation))
            if actor is not None:
                actor.set_simulate_physics(False)
                objects.append(actor)
                staged.append(kind)
        low_is_native = not (args.dense_rgb_only or args.front_reference)
        rig = spawn_sensors(world, pose, args.factor, sensors, paired_native=low_is_native, front_reference=args.front_reference)
        sequence = []
        for _ in range(5):
            sequence.append(world.tick())
            print(f"Rendered CARLA frame {sequence[-1]}.", flush=True)
        frame = sequence[-3]
        frames = collect(sensors, frame)
        captured = {mode: np.stack([frames[mode, mount.name] for mount in rig]) for mode in {key[0] for key in frames}}
        if not low_is_native:
            height, width, _ = IMAGE_SHAPE
            scale = args.factor
            captured["standard"] = captured["dense"].reshape(len(rig), height, scale, width, scale, 3).mean(axis=(2, 4)).round().astype(np.uint8)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as target:
            np.savez_compressed(target, names=np.array([mount.name for mount in rig]), frame=np.array(frame),
                                staged_actors=np.array(staged, dtype=str),
                                native_standard=np.array(low_is_native), town=np.array(args.town), **captured)
        print(f"Captured {len(rig)} synchronized native camera views in CARLA frame {frame}.", flush=True)
    finally:
        for sensor, _ in sensors.values():
            with suppress(RuntimeError):
                sensor.stop()
        with suppress(RuntimeError):
            client.apply_batch([carla.command.DestroyActor(actor) for actor, _ in sensors.values()]
                               + [carla.command.DestroyActor(actor) for actor in reversed(objects)])
            world.set_weather(original_weather)
            world.apply_settings(original)


if __name__ == "__main__":
    main()
