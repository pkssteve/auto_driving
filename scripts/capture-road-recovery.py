"""Capture front-camera road planes at known offsets on distinct CARLA roads."""

import argparse
from contextlib import suppress
from math import atan2, cos, hypot, radians, sin
import os
from pathlib import Path
from queue import Queue

import carla
import numpy as np

from avlab.camera_rig import CAMERA_RIGS, IMAGE_SHAPE, MODEL_Y_2025, policy_camera_names
from avlab.carla_env import DT, Route
from avlab.lane_steering import LANE_VIEWS, LOOKAHEAD_M
from avlab.metrics import write_json


POSES = ((0, 0), (-.45, 0), (.45, 0), (-.80, -5), (.80, 5), (-.60, 3), (.60, -3))
SURROUND_POSES = ((0, 0), (-.80, -5), (.80, 5), (-.60, 3), (.60, -3))


def sites(road_map, seed, count, excluded):
    rng = np.random.default_rng(seed)
    used = set(excluded)
    samples = road_map.generate_waypoints(5.0)
    for index in rng.permutation(len(samples)):
        start = samples[index]
        if start.is_junction or start.road_id in used:
            continue
        segment = [start]
        for _ in range(8):
            choices = [point for point in segment[-1].next(2.0)
                       if not point.is_junction and point.road_id == start.road_id
                       and point.lane_id == start.lane_id]
            if not choices:
                break
            segment.append(choices[0])
        if len(segment) != 9:
            continue
        used.add(start.road_id)
        yield segment[2], Route(segment)
        count -= 1
        if not count:
            return
    raise ValueError("Could not find enough distinct routes outside the excluded roads.")


def surround_route(start):
    """Keep an annotated view on one lane across its forward field."""
    tangent = start.transform.get_forward_vector()
    points = [start]
    for distance in range(1, 25):
        ahead = [wp for wp in start.next(float(distance))
                 if (wp.road_id, wp.lane_id) == (start.road_id, start.lane_id) and not wp.is_junction]
        if len(ahead) != 1 or tangent.dot(ahead[0].transform.get_forward_vector()) < .85:
            return None
        points.append(ahead[0])
    return Route(points)


def surround_sites(road_map, specifications, positions=()):
    if positions:
        (road_id, lane_id), = specifications
        for s in positions:
            start = road_map.get_waypoint_xodr(road_id, lane_id, s)
            route = surround_route(start) if start is not None and not start.is_junction else None
            if route is None:
                raise ValueError(f"No continuous 24 m forward field on road {road_id}, lane {lane_id}, s={s:g}.")
            yield start, route
        return
    candidates = road_map.generate_waypoints(4.0)
    for road_id, lane_id in specifications:
        matches = sorted((wp for wp in candidates if (wp.road_id, wp.lane_id) == (road_id, lane_id)
                          and not wp.is_junction), key=lambda wp: wp.s)
        for start in sorted(matches, key=lambda wp: abs(wp.s - matches[len(matches) // 2].s)):
            route = surround_route(start)
            if route is not None:
                yield start, route
                break
        else:
            raise ValueError(f"No continuous 24 m forward field on road {road_id}, lane {lane_id}.")


def camera_pose(ego, mount):
    position = ego.transform(carla.Location(x=mount.x, y=mount.y, z=mount.z))
    return carla.Transform(position, carla.Rotation(
        pitch=ego.rotation.pitch + mount.pitch, yaw=ego.rotation.yaw + mount.yaw, roll=ego.rotation.roll,
    ))


def observe(world, sensors, poses, *, settle_without_rendering=False):
    if settle_without_rendering:
        settings = world.get_settings()
        settings.no_rendering_mode = True
        world.apply_settings(settings)
    for (sensor, _), pose in zip(sensors, poses, strict=True):
        sensor.set_transform(pose)
    if settle_without_rendering:
        world.tick()
        settings.no_rendering_mode = False
        world.apply_settings(settings)
    target = None
    for _ in range(2 if settle_without_rendering else 4):
        target = world.tick()
    return read_aligned_frames(sensors, poses, target)


def read_aligned_frames(sensors, poses, target):
    frames = []
    for (_, queue), requested in zip(sensors, poses, strict=True):
        while True:
            image = queue.get(timeout=35)
            if image.frame >= target - 1:
                break
        delta = image.transform.location.distance(requested.location)
        yaw = abs((image.transform.rotation.yaw - requested.rotation.yaw + 180) % 360 - 180)
        if image.frame != target - 1 or delta > .03 or yaw > .1:
            raise RuntimeError(f"Pose did not reach camera {image.frame}: {delta:.3f} m, {yaw:.2f} degrees.")
        shape = (*IMAGE_SHAPE[:2], 4)
        frames.append(np.frombuffer(image.raw_data, dtype=np.uint8).reshape(shape)[:, :, 2::-1].copy())
    return np.stack(frames)


def surround_target(route, pose):
    yaw = radians(pose.rotation.yaw)
    world = route.points - (pose.location.x, pose.location.y)
    local = world @ np.array(((cos(yaw), -sin(yaw)), (sin(yaw), cos(yaw))))
    lateral = np.interp((2, 4, 6, 8), local[:, 0], local[:, 1])
    return [float(lateral[0]), float((lateral[2] - lateral[1]) / 2), atan2(lateral[3], 8)]


def capture(args, world, locations):
    rig = {mount.name: mount for mount in CAMERA_RIGS[MODEL_Y_2025]}
    surround = bool(args.surround_road)
    surround_poses = args.surround_pose or SURROUND_POSES
    views = policy_camera_names(MODEL_Y_2025) if surround else LANE_VIEWS
    mounts = [rig[name] for name in views]
    sensors, images, rows = [], [], []
    original = world.get_settings()
    weather = world.get_weather()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False
    try:
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(IMAGE_SHAPE[1]))
        bp.set_attribute("image_size_y", str(IMAGE_SHAPE[0]))
        bp.set_attribute("motion_blur_intensity", "0.0")
        for mount in mounts * (1 if surround else len(POSES)):
            bp.set_attribute("fov", str(mount.fov))
            sensor = world.spawn_actor(bp, camera_pose(locations[0][0].transform, mount))
            queue = Queue()
            sensors.append((sensor, queue))
            sensor.listen(queue.put_nowait)

        for index, (waypoint, route) in enumerate(locations):
            camera_poses = []
            for lateral, heading in surround_poses if surround else POSES:
                base = waypoint.transform
                pose = carla.Transform(base.location, base.rotation)
                right = pose.get_right_vector()
                pose.location.x += lateral * right.x
                pose.location.y += lateral * right.y
                pose.rotation.yaw += heading
                progress, _, _ = route.project(pose.location)
                end = route.waypoint(progress + LOOKAHEAD_M).transform.location
                x, y = end.x - pose.location.x, end.y - pose.location.y
                yaw = radians(pose.rotation.yaw)
                angle = atan2(cos(yaw) * y - sin(yaw) * x, cos(yaw) * x + sin(yaw) * y)
                poses = [camera_pose(pose, mount) for mount in mounts]
                row = {
                    "road_id": waypoint.road_id, "lane_id": waypoint.lane_id,
                    "lateral_m": lateral, "heading_deg": heading,
                    "target_angle_rad": angle, "target_distance_m": hypot(x, y),
                }
                if surround:
                    row.update(lane_pose=surround_target(route, pose), waypoint_s_m=waypoint.s)
                    first = observe(world, sensors, poses, settle_without_rendering=True)
                    if args.measure_settling and (lateral, heading) == (0, 0):
                        world.tick()
                        settled = read_aligned_frames(sensors, poses, world.tick())
                        world.tick()
                        later = read_aligned_frames(sensors, poses, world.tick()).astype(np.int16)
                        row['raw_rgb_mae_to_later'] = float(abs(first.astype(np.int16) - later).mean())
                        row['settled_rgb_mae_to_later'] = float(abs(settled.astype(np.int16) - later).mean())
                        first = settled
                    images.append(first)
                    print(f"Road {waypoint.road_id}: offset {lateral:+.2f} m, heading {heading:+.1f}°", flush=True)
                else:
                    row["split"] = "train" if index < args.train_roads else "validation"
                    camera_poses.extend(poses)
                rows.append(row)
            if not surround:
                frames = observe(world, sensors, camera_poses)
                images.extend(frames.reshape(len(POSES), len(mounts), *IMAGE_SHAPE))
            np.savez_compressed(args.output / "next-poses.npz", rgb=np.stack(images))
            (args.output / "next-poses.npz").replace(args.output / "poses.npz")
            write_json(args.output / "capture.json", {"views": views, "seed": args.seed, "poses": rows})
            print(f"Road {waypoint.road_id}: {len(surround_poses if surround else POSES)} poses captured", flush=True)
    finally:
        for sensor, _ in reversed(sensors):
            with suppress(RuntimeError):
                sensor.stop()
                sensor.destroy()
        with suppress(RuntimeError):
            world.set_weather(weather)
            world.apply_settings(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7120)
    parser.add_argument("--train-roads", type=int, default=5)
    parser.add_argument("--validation-roads", type=int, default=2)
    parser.add_argument("--exclude-road", type=int, action="append", default=[])
    parser.add_argument("--surround-road", type=int, nargs=2, action="append", metavar=("ROAD", "LANE"),
                        help="Capture all exterior cameras and 3D lane supervision on the specified Town04 lane.")
    parser.add_argument("--surround-s", type=float, action="append", default=[], metavar="METERS",
                        help="Place the capture at this OpenDRIVE s coordinate on a single specified lane.")
    parser.add_argument("--measure-settling", action="store_true",
                        help="Compare early and settled camera exposures at the centered surround poses.")
    parser.add_argument("--surround-pose", type=float, nargs=2, action="append", metavar=("OFFSET_M", "HEADING_DEG"),
                        help="Override the surround poses with specific lateral offsets and headings.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_roads, args.validation_roads) < 1:
        parser.error("Choose at least one road for each split.")
    if args.surround_s and (len(args.surround_road or ()) != 1
                            or any(not np.isfinite(s) or s < 0 for s in args.surround_s)):
        parser.error("Surround positions require exactly one surround lane and finite nonnegative s coordinates.")
    if args.surround_pose and (not args.surround_road or any(
            not -1.25 <= offset <= 1.25 or not -10. <= heading <= 10. for offset, heading in args.surround_pose)):
        parser.error("Surround poses require a specified lane with offsets within 1.25 m and headings within 10 degrees.")
    if args.measure_settling and (not args.surround_road
                                  or (args.surround_pose and [0., 0.] not in args.surround_pose)):
        parser.error("Camera settling measurements require a centered surround pose.")
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(100)
    cache = Path(os.environ.get("AV_CARLA_CACHE", ".runtime/carla-cache")).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if not client.set_files_base_folder(str(cache)):
        raise RuntimeError(f"Could not use CARLA cache {cache}.")
    world = client.get_world()
    if world.get_map().name.rsplit("/", 1)[-1] != "Town04":
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        settings.no_rendering_mode = True
        world.apply_settings(settings)
        world = client.load_world("Town04", reset_settings=False)
    print(f"Collecting in {world.get_map().name}", flush=True)
    road_map = world.get_map()
    locations = list(surround_sites(road_map, args.surround_road, args.surround_s) if args.surround_road else
                     sites(road_map, args.seed, args.train_roads + args.validation_roads, args.exclude_road))
    args.output.mkdir(parents=True, exist_ok=False)
    capture(args, world, locations)


if __name__ == "__main__":
    main()
