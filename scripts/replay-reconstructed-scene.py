"""Export camera-derived scene observations and replay them without RGB."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from avlab.metrics import write_json
from avlab.semantic_world import ReconstructedScene, SemanticDriver, semantic_metadata
from avlab.surround import GRID_SHAPE
from avlab.voxel_lane import attenuate_lane_markings


SCENE_FORMAT = "semantic-scene-replay-v1"
VEHICLE_FIELDS = ("speed", "steering_angle_deg", "regenerative_decel_mps2", "measured_speed_mps")


def telemetry(data, count):
    ticks = data["ticks"]
    speed = data["speed"]
    dt = data["dt_s"].item()
    result = {"ticks": ticks, "dt_s": np.array(dt), "speed": speed}
    if (ticks.shape != (count,) or not np.issubdtype(ticks.dtype, np.integer) or not count or ticks[0] != 0
            or not (np.diff(ticks) > 0).all() or speed.ndim != 1 or ticks[-1] >= len(speed)
            or not np.isfinite(dt) or dt <= 0):
        raise ValueError("Scene exposure ticks and control timing must be aligned.")
    for field in VEHICLE_FIELDS:
        if field in data:
            values = data[field]
            if values.shape != speed.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid per-tick values for {field}.")
            if field == "measured_speed_mps" and (values < 0).any():
                raise ValueError("Measured speed cannot be negative.")
            result[field] = values
    return result


def export(args):
    driver = SemanticDriver(args.checkpoint, "cpu")
    if not 0 <= args.lane_marking_strength <= 1:
        raise ValueError("Lane-marking strength must be between 0 and 1.")
    if args.lane_marking_strength != 1. and driver.policy.voxel_lane is None:
        raise ValueError("Reduced lane paint requires a policy that reads voxel lane evidence.")
    with np.load(args.capture, allow_pickle=False) as data:
        rgb = data["rgb"]
        output = telemetry(data, len(rgb))
    scenes = []
    measured = output.get("measured_speed_mps", [None] * len(output["speed"]))
    for image, tick in zip(rgb, output["ticks"], strict=True):
        speed = driver.observed_speed(output["speed"][tick], measured[tick])
        geometry, semantics = driver.observe(image, speed, time_s=tick * output["dt_s"].item())
        semantics = attenuate_lane_markings(semantics, args.lane_marking_strength)
        scenes.append(driver.reconstructed_scene(geometry, semantics))
    for field in ("geometry", "semantics", "pedestrian_support", "lane_pose"):
        if getattr(scenes[0], field) is not None:
            output[field] = np.stack([np.asarray(getattr(scene, field)) for scene in scenes])
    output.update(format=np.array(SCENE_FORMAT), metadata=np.array(json.dumps(semantic_metadata(), sort_keys=True)),
                  source=np.array(args.capture.name), lane_marking_strength=np.array(args.lane_marking_strength))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **output)


def read_scene(data):
    if data["format"].item() != SCENE_FORMAT or json.loads(data["metadata"].item()) != json.loads(json.dumps(semantic_metadata())):
        raise ValueError("Unexpected scene replay format, camera calibration, or semantic grid.")
    geometry, semantics = data["geometry"], data["semantics"]
    count = len(geometry)
    expected = {"geometry": ((count, *GRID_SHAPE), np.int8),
                "semantics": ((count, len(semantic_metadata()["classes"]), *GRID_SHAPE), np.uint8),
                "pedestrian_support": ((count, *GRID_SHAPE), np.uint8)}
    support = data.get("pedestrian_support")
    for key, values in (("geometry", geometry), ("semantics", semantics), ("pedestrian_support", support)):
        shape, dtype = expected[key]
        if values is not None and (values.shape != shape or values.dtype != dtype):
            raise ValueError(f"Invalid {key} shape or dtype.")
    lane_pose = data.get("lane_pose")
    if lane_pose is not None and (lane_pose.shape != (count, 3) or not np.isfinite(lane_pose).all()):
        raise ValueError("The scene must have three finite lane measurements per exposure.")
    observations = [ReconstructedScene(torch.from_numpy(geometry[i]), torch.from_numpy(semantics[i]),
                                      None if support is None else torch.from_numpy(support[i]),
                                      None if lane_pose is None else tuple(lane_pose[i]))
                    for i in range(count)]
    return telemetry(data, count), observations


def replay(args):
    driver = SemanticDriver(args.checkpoint, "cpu", load_perception=False)
    with np.load(args.scene, allow_pickle=False) as data:
        signals, observations = read_scene(data)
        source = data["source"].item()
        marking_strength = data["lane_marking_strength"].item() if "lane_marking_strength" in data else 1.
    report = json.loads(args.verify_report.read_text()) if args.verify_report else None
    driver.reset(previous_brake=float(report.get("start_stopped", False)) if report else args.previous_brake)
    angle = signals.get("steering_angle_deg")
    regen = signals.get("regenerative_decel_mps2")
    measured = signals.get("measured_speed_mps", [None] * len(signals["speed"]))
    frames = dict(zip(signals["ticks"], observations, strict=True))
    commands = []
    for tick, navigation_speed in enumerate(signals["speed"]):
        speed = driver.observed_speed(navigation_speed, measured[tick])
        if tick in frames:
            scene = driver.observe_reconstructed(frames[tick], speed, time_s=tick * signals["dt_s"].item())
        commands.append(driver.control(*scene, speed, steering_angle_deg=None if angle is None else float(angle[tick]),
                                       regenerative_decel_mps2=None if regen is None else float(regen[tick])))
    commands = np.stack(commands)
    result = {"control_ticks": len(commands), "scene_exposures": len(frames), "rgb_used": False,
              "requested": commands.tolist()}
    if report is not None:
        if report.get("steering", "policy") != "policy":
            raise ValueError("Verification requires a recorded drive controlled by the learned policy.")
        if marking_strength != report.get("lane_marking_strength", 1.):
            raise ValueError("The scene and report must have the same lane-marking strength.")
        episode, = (row for row in report["results"]
                    if source == f"{row['scenario']}-{row['controller']}-{row['seed']}-cameras.npz")
        original = np.asarray([row["requested"] for row in episode["trace"]])
        np.testing.assert_allclose(commands, original, atol=2e-6, rtol=0)
        result["maximum_command_difference"] = float(np.abs(commands - original).max())
        result["original_actions_verified"] = True
    write_json(args.output, result)
    print({key: value for key, value in result.items() if key != "requested"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    exporter = modes.add_parser("export")
    exporter.add_argument("--capture", type=Path, required=True)
    exporter.add_argument("--lane-marking-strength", type=float, default=1.)
    exporter.set_defaults(run=export)
    player = modes.add_parser("replay")
    player.add_argument("--scene", type=Path, required=True)
    initialization = player.add_mutually_exclusive_group()
    initialization.add_argument("--verify-report", type=Path)
    initialization.add_argument("--previous-brake", type=float, default=0.0)
    player.set_defaults(run=replay)
    for command in (exporter, player):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.run(args)


if __name__ == "__main__":
    main()
