"""Collect synchronized single-view supervision on CARLA roads with opposing lanes."""

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
from queue import Empty, Queue

import carla
import numpy as np

from avlab.camera_rig import DEPTH_STRIDE, IMAGE_SHAPE, MODEL_Y_2025, CAMERA_RIGS, policy_camera_names
from avlab.carla_env import metric_depth_cm
from avlab.metrics import write_json
from avlab.semantic_labels import CENTERLINE, CLASSES, SemanticLabels


def sites(road_map, labeler):
    by_road = defaultdict(list)
    for wp in road_map.generate_waypoints(4.0):
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving or abs(wp.lane_id) != 1:
            continue
        point = wp.transform.location
        right = wp.transform.get_right_vector()
        if not any(labeler._is_centerline(carla.Location(*(getattr(p, a) for a in "xyz")))
                   for p in (point + right * wp.lane_width / 2, point - right * wp.lane_width / 2)):
            continue
        if any(next_wp.road_id == wp.road_id for next_wp in wp.next(8.0)):
            by_road[wp.road_id].append(wp)
    return by_road


def camera_transform(ego, mount):
    location = ego.transform(carla.Location(x=mount.x, y=mount.y, z=mount.z))
    rotation = carla.Rotation(
        pitch=ego.rotation.pitch + mount.pitch,
        yaw=ego.rotation.yaw + mount.yaw,
        roll=ego.rotation.roll,
    )
    return carla.Transform(carla.Location(location.x, location.y, location.z), rotation)


def frame_from(queue, earliest):
    packets = {}
    while True:
        try:
            image = queue.get(timeout=20 if not packets else 0.2)
        except Empty:
            return packets
        if image.frame >= earliest:
            packets[image.frame] = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(*IMAGE_SHAPE[:2], 4)


def capture(world, sensors, packets, transform):
    for actor in sensors:
        actor.set_transform(transform)
    first = world.tick()
    for _ in range(8):
        world.tick()
    images = [frame_from(queue, first + 1) for queue in packets]
    common = set.intersection(*(set(stream) for stream in images))
    if not common:
        raise RuntimeError(f"No synchronized RGB, depth and labels after {first}; got {[list(s) for s in images]}")
    frame = max(common)
    return [stream[frame] for stream in images]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=2440)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--poses", type=int, default=18)
    args = parser.parse_args()
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(75)
    cache = Path(os.environ.get("AV_CARLA_CACHE", ".runtime/carla-cache")).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if not client.set_files_base_folder(str(cache)):
        raise RuntimeError(f"Could not configure CARLA cache under {cache}")
    world = client.get_world()
    restored = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    settings.no_rendering_mode = False
    names = policy_camera_names(MODEL_Y_2025)
    camera = names.index("front_main")
    mount = CAMERA_RIGS[MODEL_Y_2025][camera]
    labeler = SemanticLabels(world.get_map())
    roads = sites(world.get_map(), labeler)
    print("Eligible sites by road:", {road: len(wps) for road, wps in roads.items()}, flush=True)
    selected = sorted(roads, key=lambda road: len(roads[road]), reverse=True)[:6]
    if len(selected) < 2:
        raise RuntimeError("Need distinct roads for training and validation.")
    poses = []
    for index in range(args.poses):
        road = selected[index % len(selected)]
        location_index = index // len(selected) % len(roads[road])
        poses.append((road, roads[road][location_index]))
    sensors, packets, results = [], [], []
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        world.apply_settings(settings)
        library = world.get_blueprint_library()
        initial = camera_transform(poses[0][1].transform, mount)
        for name in ("rgb", "depth", "semantic_segmentation"):
            blueprint = library.find(f"sensor.camera.{name}")
            blueprint.set_attribute("image_size_x", str(IMAGE_SHAPE[1]))
            blueprint.set_attribute("image_size_y", str(IMAGE_SHAPE[0]))
            blueprint.set_attribute("fov", str(mount.fov))
            blueprint.set_attribute("sensor_tick", "0.15")
            if name == "rgb":
                blueprint.set_attribute("motion_blur_intensity", "0.0")
            actor = world.spawn_actor(blueprint, initial)
            queue = Queue()
            actor.listen(queue.put_nowait)
            sensors.append(actor)
            packets.append(queue)
        for index, (road, wp) in enumerate(poses):
            ego = wp.transform
            rgb, depth, tagged = capture(world, sensors, packets, camera_transform(ego, mount))
            images = np.zeros((len(names), *IMAGE_SHAPE), dtype=np.uint8)
            reference = np.full((len(names), *metric_depth_cm(depth).shape), 6000, dtype=np.uint16)
            tags = np.zeros(reference.shape, dtype=np.uint8)
            images[camera] = rgb[:, :, 2::-1]
            reference[camera] = metric_depth_cm(depth)
            tags[camera] = tagged[::DEPTH_STRIDE, ::DEPTH_STRIDE, 2]
            labels = labeler(tags, reference, ego)
            if not np.any(labels == CENTERLINE):
                print(f"Road {road}, pose {index}, centerline pixels absent", flush=True)
                continue
            labels[np.arange(len(names)) != camera] = 255
            split = "validation" if road == selected[1] else "train"
            folder = args.output / split / f"seed-{32000 + index:06d}"
            folder.mkdir(parents=True)
            fields = {"camera": images[None], "depth_cm": reference[None], "semantic": labels[None],
                      "nav": np.zeros((1, 3), np.float32), "action": np.zeros((1, 3), np.float32)}
            for key, value in fields.items():
                np.save(folder / f"{key}.npy", value, allow_pickle=False)
            pixels = Counter(labels[camera].ravel().tolist())
            result = {"road": road, "split": split, "pose": index, "pixels": {CLASSES[k]: v for k, v in pixels.items()}}
            results.append(result)
            print(result, flush=True)
            write_json(args.output / "capture.json", {"town": world.get_map().name, "camera": names[camera], "results": results})
    finally:
        for actor in reversed(sensors):
            actor.stop()
            actor.destroy()
        world.apply_settings(restored)


if __name__ == "__main__":
    main()
