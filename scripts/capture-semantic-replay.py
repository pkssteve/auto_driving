"""Collect synchronized CARLA labels at poses from a recorded drive."""

import argparse
from contextlib import suppress
import json
from math import atan2, cos, degrees, radians
from pathlib import Path
import runpy
from types import SimpleNamespace

import carla
import numpy as np

from avlab.camera_rig import CAMERA_RIGS, DEPTH_STRIDE, MODEL_Y_2025
from avlab.carla_env import DT, metric_depth_cm
from avlab.dynamic_carla import MovingHazardEnv
from avlab.metrics import write_json
from avlab.semantic_labels import SemanticLabels


MOUNTS = tuple(camera for camera in CAMERA_RIGS[MODEL_Y_2025] if camera.exterior)


def aligned(packets, transform, group, *, modalities=3):
    vehicle = np.asarray(transform.get_matrix())
    for packet, mount in zip(packets, group * modalities, strict=True):
        local = carla.Transform(carla.Location(x=mount.x, y=mount.y, z=mount.z),
                                carla.Rotation(pitch=mount.pitch, yaw=mount.yaw))
        expected = vehicle @ local.get_matrix()
        actual = np.asarray(packet.transform.get_matrix())
        if np.linalg.norm(expected[:3, 3] - actual[:3, 3]) > .035 or not np.allclose(
                expected[:3, :3], actual[:3, :3], atol=.015, rtol=0):
            return False
    return True


def poses(env, episode, ticks, progress):
    targets = []
    for reference in (False, True):
        if reference and not progress:
            break
        env.prepare(episode["seed"])
        initial = episode["initial"]
        settle = 3 if any(env.lane_start) else 0
        warmup = initial.get("pre_event_steps")
        if not settle:
            while env.state["progress"] < initial["ego_progress_m"] - .125:
                env.advance_preparation()
        else:
            if warmup is None:
                raise ValueError("A staged replay needs the recorded approach tick count.")
            if env.steps > warmup - settle:
                raise ValueError("The recorded approach ended before the recreated preparation.")
            for _ in range(warmup - settle - env.steps):
                env.advance_preparation()
            # Enabling the renderer during the original approach may have advanced a physics tick.
            expected_travel = initial["ego_speed_mps"] * settle * DT * cos(radians(env.lane_start[1]))
            target = initial["ego_progress_m"] - expected_travel
            for _ in range(3):
                if env.state["progress"] >= target - .125:
                    break
                env.advance_preparation()
            env.stage_lane_start(settle)
        measured = env.hazard_measurements()
        tolerances = {"ego_progress_m": .15, "ego_lateral_m": .08, "ego_speed_mps": .18}
        if any(abs(measured[key] - initial[key]) > limit for key, limit in tolerances.items()):
            raise RuntimeError(f"The recreated approach does not match the original drive: {measured}.")
        env.event_active = True
        pending = list(progress)
        for tick, row in enumerate(episode["trace"]):
            location = env.state["progress"]
            if not reference and tick in ticks:
                recorded = initial if tick == 0 else episode["trace"][tick - 1]
                measured = env.hazard_measurements()
                if any(abs(measured[key] - recorded[key]) > limit for key, limit in tolerances.items()):
                    raise RuntimeError(f"The recreated vehicle pose or speed diverged at tick {tick}: {measured}.")
                targets.append((env.ego.get_transform(), {"replay_tick": tick, "progress_m": location,
                                                         "lateral_m": measured["ego_lateral_m"]}))
            if reference and pending and location >= pending[0]:
                targets.append((env.ego.get_transform(), {"reference_progress_m": pending.pop(0), "progress_m": location}))
            action = env.cruising() if reference else row["requested"]
            _, _, ended, truncated, info = env.step(action)
            if ended or truncated:
                recorded_end = (not reference and tick == len(episode["trace"]) - 1
                                and info["outcome"] == episode["outcome"])
                if info["outcome"] != "success" and not recorded_end:
                    raise RuntimeError(f"Reference pose collection ended with {info['outcome']}.")
                break
        if reference and pending:
            raise RuntimeError(f"The reference drive did not reach {pending}.")
    return targets


def projected_poses(env, episode, ticks):
    """Stage approximated camera poses from recorded route-relative telemetry."""
    env.prepare(episode["seed"])
    route = env.route
    elevation = np.asarray([waypoint.transform.location.z for waypoint in route.waypoints])
    ego = env.ego.get_location()
    progress, _, _ = route.project(ego)
    height = ego.z - np.interp(progress, route.distances, elevation)
    recorded = [episode["initial"], *episode["trace"][:-1]]
    targets = []
    for tick in sorted(ticks):
        row = recorded[tick]
        progress, lateral = row["ego_progress_m"], row["ego_lateral_m"]
        if not 0 <= progress <= route.distances[-1]:
            raise ValueError(f"Recorded pose is outside the prepared route at tick {tick}.")
        index = min(int(np.searchsorted(route.distances, progress, side="right") - 1), len(route.directions) - 1)
        x, y = route.directions[index]
        along = progress - route.distances[index]
        position = route.points[index] + np.asarray((x * along - y * lateral, y * along + x * lateral))
        heading = row.get("heading_error_rad", radians(row.get("ego_heading_error_deg", 0.)))
        ground = route.waypoints[index].transform.rotation
        transform = carla.Transform(
            carla.Location(x=float(position[0]), y=float(position[1]),
                           z=float(np.interp(progress, route.distances, elevation) + height)),
            carla.Rotation(pitch=ground.pitch, yaw=degrees(atan2(y, x) + heading), roll=ground.roll),
        )
        targets.append((transform, {"replay_tick": tick, "progress_m": progress, "lateral_m": lateral,
                                    "projected_pose": True}))
    return targets


def recorded_poses(env, episode, ticks, camera_archive):
    """Stage the camera exposures using the original recorded vehicle transforms."""
    expected_name = f"{episode['scenario']}-{episode['controller']}-{episode['seed']}-cameras.npz"
    if camera_archive.name != expected_name:
        raise ValueError(f"The camera archive for this report must be named {expected_name}.")
    with np.load(camera_archive, allow_pickle=False) as archive:
        transforms = archive.get("ego_transform_xyz_pitch_yaw_roll")
        exposures = archive["ticks"]
    if (exposures.ndim != 1 or not np.issubdtype(exposures.dtype, np.integer)
            or not (np.diff(exposures) > 0).all() or not ticks.issubset(exposures)
            or transforms is None or transforms.shape != (len(exposures), 6)
            or not np.issubdtype(transforms.dtype, np.floating) or not np.isfinite(transforms).all()):
        raise ValueError("The camera archive needs finite original transforms for the requested exposure ticks.")
    env.prepare(episode["seed"])
    return [(carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)),
             {"replay_tick": tick, "recorded_transform": [x, y, z, pitch, yaw, roll]})
            for tick, (x, y, z, pitch, yaw, roll) in zip(map(int, exposures), transforms, strict=True) if tick in ticks]


def capture(env, targets, *, attach_group, read_group):
    env.ego.set_simulate_physics(False)
    settings = env.world.get_settings()
    settings.no_rendering_mode = False
    env.world.apply_settings(settings)
    all_rgb, all_depth, all_tags = [], [], []
    for begin in range(0, len(MOUNTS), 4):
        group = MOUNTS[begin:begin + 4]
        requests = [(modality, mount) for modality in ("rgb", "depth", "semantic_segmentation") for mount in group]
        sensors = []
        try:
            attach_group(env, requests, sensors, fixed_exposure=env.fixed_camera_exposure)
            rgb, depth, tags = [], [], []
            for transform, record in targets:
                env.ego.set_transform(transform)
                earliest = env.world.tick()
                frame, pixels = read_group(env, sensors, earliest + 1,
                                           check=lambda packets: aligned(packets, transform, group))
                if env.ego.get_location().distance(transform.location) > .02:
                    raise RuntimeError("The staged vehicle moved during recording.")
                size = len(group)
                rgb.append(np.stack([image[:, :, 2::-1] for image in pixels[:size]]))
                depth.append(np.stack([metric_depth_cm(image) for image in pixels[size:2 * size]]))
                tags.append(np.stack([image[::DEPTH_STRIDE, ::DEPTH_STRIDE, 2] for image in pixels[2 * size:]]))
                record.setdefault("frames", []).append(frame)
                print(f"camera group {begin // 4 + 1}, {record}", flush=True)
            all_rgb.append(np.stack(rgb))
            all_depth.append(np.stack(depth))
            all_tags.append(np.stack(tags))
        finally:
            for actor, _ in reversed(sensors):
                with suppress(RuntimeError):
                    actor.stop()
                    actor.destroy()
    return tuple(np.concatenate(parts, axis=1) for parts in (all_rgb, all_depth, all_tags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tick", type=int, nargs="+", required=True)
    parser.add_argument("--reference-progress", type=float, nargs="+", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--projected-poses", action="store_true",
                      help="Use approximate route-relative poses when controls cannot reproduce a drive.")
    mode.add_argument("--recorded-transforms", type=Path,
                      help="Use the vehicle transforms in the original camera recording.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    episode, = report["results"]
    if episode["scenario"] not in ("lane", "obstacle"):
        parser.error("Pose replay capture expects a lane or stationary obstacle drive report.")
    if (args.projected_poses or args.recorded_transforms) and args.reference_progress:
        parser.error("Staged poses require exposure ticks from the saved drive.")
    if any(tick < 0 or tick >= len(episode["trace"]) or not episode["trace"][tick]["camera_updated"]
           for tick in args.tick):
        parser.error("Each tick must identify a camera exposure in the saved drive.")
    args.output.mkdir(parents=True, exist_ok=False)
    options = SimpleNamespace(port=args.port, town=report.get("town", "Town04"),
                              pedestrian_conflict=False, start_stopped=False,
                              approach_prepare_progress=report.get("approach_prepare_progress_m", 33.5),
                              lane_start_offset=report.get("lane_start_offset_m", 0),
                              lane_start_heading=report.get("lane_start_heading_deg", 0),
                              lane_road=report.get("lane_road"), event_ticks=report["event_ticks"],
                              lane_runway_m=report.get("lane_runway_m"),
                              pedestrian_release_delay=None, capture_only_rendering=False,
                              fixed_camera_exposure=report.get("fixed_camera_exposure", False),
                              fixed_forward_gear=report.get("fixed_forward_gear", False),
                              friction_force_gain=report.get("friction_force_gain_mps2"),
                              camera_every=round(report["camera_period_s"] / DT))
    env = MovingHazardEnv(options, episode["scenario"])
    try:
        if report.get("sun_altitude_deg") is not None:
            weather = env.world.get_weather()
            weather.sun_altitude_angle = report["sun_altitude_deg"]
            env.world.set_weather(weather)
        ticks = set(args.tick)
        if args.recorded_transforms:
            capture_mode = "recorded_transforms"
            targets = recorded_poses(env, episode, ticks, args.recorded_transforms)
        elif args.projected_poses:
            capture_mode = "projected_pose"
            targets = projected_poses(env, episode, ticks)
        else:
            capture_mode = "action_replay"
            targets = poses(env, episode, ticks, sorted(set(args.reference_progress)))
        print(f"Prepared {len(targets)} poses for three camera modalities.", flush=True)
        helpers = runpy.run_path(str(Path(__file__).with_name("capture-pedestrian-diagnostic.py")))
        rgb, depth, tags = capture(env, targets, attach_group=helpers["attach_group"], read_group=helpers["read_group"])
        laboratory = SemanticLabels(env.map)
        classes = np.stack([laboratory(tags[i], depth[i], pose) for i, (pose, _) in enumerate(targets)])
        np.savez_compressed(args.output / "supervision.npz", rgb=rgb, depth_cm=depth, semantic=classes, tags=tags)
        write_json(args.output / "capture.json", {"seed": episode["seed"], "dt_s": DT,
                                                "scenario": episode["scenario"], "town": options.town,
                                                "capture_mode": capture_mode,
                                                "fixed_camera_exposure": options.fixed_camera_exposure,
                                                "cameras": [mount.name for mount in MOUNTS],
                                                "poses": [row for _, row in targets]})
    finally:
        env.close()


if __name__ == "__main__":
    main()
