"""Capture supervised multiview obstacle examples at different points along a CARLA lane."""

import argparse
from math import atan2, degrees
from pathlib import Path
import runpy
from types import SimpleNamespace

import carla
import numpy as np

from avlab.carla_env import DT
from avlab.dynamic_carla import MovingHazardEnv
from avlab.metrics import write_json
from avlab.semantic_labels import SemanticLabels


def positions(env, distances):
    route = env.route
    ego = env.ego.get_location()
    initial, _, _ = route.project(ego)
    actor_progress, _, _ = route.project(env.hazard.get_location())
    heights = np.asarray([waypoint.transform.location.z for waypoint in route.waypoints])
    height_offset = ego.z - np.interp(initial, route.distances, heights)
    targets = []
    for distance in distances:
        progress = actor_progress - distance
        if not 0. <= progress < route.distances[-1]:
            raise ValueError(f"Distance {distance:.1f} m lies outside the prepared route.")
        index = min(int(np.searchsorted(route.distances, progress, side="right") - 1), len(route.directions) - 1)
        if index < 0:
            raise ValueError("The CARLA route has no starting segment.")
        dx, dy = route.directions[index]
        x, y = route.points[index] + (progress - route.distances[index]) * route.directions[index]
        floor = float(np.interp(progress, route.distances, heights))
        orientation = route.waypoints[index].transform.rotation
        pose = carla.Transform(carla.Location(x=float(x), y=float(y), z=floor + float(height_offset)),
                               carla.Rotation(pitch=orientation.pitch, yaw=degrees(atan2(dy, dx)),
                                              roll=orientation.roll))
        targets.append((pose, {"progress_m": progress, "target_gap_m": distance, "road_id": route.waypoints[index].road_id}))
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--distances", type=float, nargs="+", default=[14., 10., 6.])
    parser.add_argument("--sun-altitudes", type=float, nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(args.seeds) != len(args.sun_altitudes) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide one sun altitude for each distinct seed.")
    if not all(0. < d <= 35. for d in args.distances):
        parser.error("Distances must be positive and within 35 meters.")
    if not all(-90. <= angle <= 90. for angle in args.sun_altitudes):
        parser.error("Sun altitude must be within 90 degrees of the horizon.")
    scripts = Path(__file__).parent
    native = runpy.run_path(str(scripts / "capture-semantic-replay.py"))
    cameras = runpy.run_path(str(scripts / "capture-pedestrian-diagnostic.py"))
    options = SimpleNamespace(port=args.port, pedestrian_conflict=False, start_stopped=False,
                              approach_prepare_progress=27., lane_start_offset=0., lane_start_heading=0.,
                              pedestrian_release_delay=None, capture_only_rendering=False, camera_every=7)
    args.output.mkdir(parents=True, exist_ok=False)
    for seed, angle in zip(args.seeds, args.sun_altitudes, strict=True):
        env = MovingHazardEnv(options, "obstacle")
        try:
            env.prepare(seed)
            weather = env.world.get_weather()
            weather.sun_altitude_angle = angle
            env.world.set_weather(weather)
            if env.hazard is None:
                raise RuntimeError("Could not place the stationary obstacle.")
            targets = positions(env, args.distances)
            rgb, depth, tags = native["capture"](env, targets, attach_group=cameras["attach_group"],
                                                 read_group=cameras["read_group"])
            labels = SemanticLabels(env.map)
            semantic = np.stack([labels(tags[k], depth[k], pose) for k, (pose, _) in enumerate(targets)])
            output = args.output / f"seed-{seed}"
            output.mkdir()
            np.savez_compressed(output / "supervision.npz", rgb=rgb, depth_cm=depth, semantic=semantic, tags=tags)
            write_json(output / "capture.json", {"seed": seed, "scenario": "obstacle", "dt_s": DT,
                                                 "capture_mode": "staged_route", "sun_altitude_deg": angle,
                                                 "cameras": [mount.name for mount in native["MOUNTS"]],
                                                 "poses": [record for _, record in targets]})
        finally:
            env.close()


if __name__ == "__main__":
    main()
