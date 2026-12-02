"""Collect full-resolution, synchronized paint labels from specified CARLA roads."""

import argparse
from contextlib import suppress
import os
from pathlib import Path
from queue import Queue

import carla
import numpy as np

from avlab.camera_rig import IMAGE_SHAPE
from avlab.carla_env import DT, metric_depth_cm
from avlab.metrics import write_json
from avlab.semantic_labels import CENTERLINE, LANE_LINE, SemanticLabels
from avlab.surround import CAMERA_NAMES, MOUNTS


def sites(road_map, road_id, lane_id):
    points = sorted((wp for wp in road_map.generate_waypoints(3.) if wp.road_id == road_id
                     and wp.lane_id == lane_id and not wp.is_junction), key=lambda wp: wp.s)
    usable = [wp for wp in points if any(ahead.road_id == road_id for ahead in wp.next(18.))]
    if len(usable) < 3:
        raise ValueError(f"Road {road_id}, lane {lane_id} has fewer than three usable sites.")
    return [usable[round((len(usable) - 1) * part)] for part in (.20, .5, .80)]


def camera_pose(ego, mount):
    position = ego.transform(carla.Location(x=mount.x, y=mount.y, z=mount.z))
    return carla.Transform(position, carla.Rotation(pitch=ego.rotation.pitch + mount.pitch,
                                                   yaw=ego.rotation.yaw + mount.yaw, roll=ego.rotation.roll))


def collect(world, args):
    original = world.get_settings()
    weather = world.get_weather()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = True
    camera = CAMERA_NAMES.index(args.view)
    mount = MOUNTS[camera]
    road_map = world.get_map()
    labeler = SemanticLabels(road_map, stride=1)
    library = world.get_blueprint_library()
    sensors = []
    args.output.mkdir(parents=True, exist_ok=False)
    rows, images, depths, annotations = [], [], [], []
    try:
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        for kind in ("rgb", "depth", "semantic_segmentation"):
            bp = library.find(f"sensor.camera.{kind}")
            bp.set_attribute("image_size_x", str(IMAGE_SHAPE[1]))
            bp.set_attribute("image_size_y", str(IMAGE_SHAPE[0]))
            bp.set_attribute("fov", str(mount.fov))
            if kind == "rgb":
                bp.set_attribute("motion_blur_intensity", "0.0")
            actor = world.spawn_actor(bp, carla.Transform(carla.Location(z=30.0)))
            queue = Queue()
            actor.listen(queue.put_nowait)
            sensors.append((actor, queue))
        for road, lane in args.lane:
            locations = sites(road_map, road, lane)
            for point, (lateral, heading) in zip(locations, ((-.60, -3), (0., 0), (.60, 4)), strict=True):
                ego = point.transform
                right = ego.get_right_vector()
                ego.location.x += right.x * lateral
                ego.location.y += right.y * lateral
                ego.rotation.yaw += heading
                intended = camera_pose(ego, mount)
                for sensor, _ in sensors:
                    sensor.set_transform(intended)
                world.tick()
                settings.no_rendering_mode = False
                world.apply_settings(settings)
                for _ in range(3):
                    frame = world.tick()
                packets = []
                for _, queue in sensors:
                    while True:
                        packet = queue.get(timeout=40)
                        if packet.frame >= frame - 1:
                            break
                    yaw = (packet.transform.rotation.yaw - intended.rotation.yaw + 180) % 360 - 180
                    if (packet.frame != frame - 1 or packet.transform.location.distance(intended.location) > .03
                            or abs(yaw) > .1):
                        raise RuntimeError(f"Misaligned camera on road {road}, frame {packet.frame}.")
                    packets.append(np.frombuffer(packet.raw_data, dtype=np.uint8).reshape(*IMAGE_SHAPE[:2], 4))
                settings.no_rendering_mode = True
                world.apply_settings(settings)
                rgb, depth, tags = packets
                depth = metric_depth_cm(depth, stride=1)
                labels = labeler.view(tags[..., 2], depth, ego, camera)
                rows.append({"road": road, "lane": lane, "s": point.s, "view": CAMERA_NAMES[camera],
                             "centerline_pixels": int(np.count_nonzero(labels == CENTERLINE)),
                             "other_paint_pixels": int(np.count_nonzero(labels == LANE_LINE))})
                images.append(rgb[..., 2::-1].copy())
                depths.append(depth)
                annotations.append(labels)
                print(rows[-1], flush=True)
            partial = args.output / "photos.pending.npz"
            np.savez_compressed(partial, rgb=np.stack(images), depth_cm=np.stack(depths), labels=np.stack(annotations),
                                road=np.asarray([row["road"] for row in rows]),
                                view=np.asarray([CAMERA_NAMES.index(row["view"]) for row in rows]))
            partial.replace(args.output / "photos.npz")
            write_json(args.output / "capture.json", {"town": road_map.name, "frames": rows})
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
    parser.add_argument("--port", type=int, default=2700)
    parser.add_argument("--lane", type=int, nargs=2, action="append", metavar=("ROAD", "LANE"), required=True)
    parser.add_argument("--view", choices=CAMERA_NAMES, default="front_main")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(120)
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
    collect(world, args)


if __name__ == "__main__":
    main()
