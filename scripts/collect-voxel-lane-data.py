"""Collect camera-reconstructed lane evidence with recorded CARLA supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from avlab.camera_rig import MODEL_Y_2025, policy_camera_names
from avlab.lane_steering import LANE_POSE_SCALE
from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver
from avlab.voxel_lane import lane_volume


def target(state):
    lateral = -state["ego_lateral_m"]
    heading = -state["heading_error_rad"]
    lookahead = state["ego_route_angle_rad"]
    slope = np.tan(heading)
    curvature = np.clip((8 * np.tan(lookahead) - lateral - 8 * slope) / 32, -.023, .023)
    return np.asarray((lateral + 2 * slope + 2 * curvature, slope + 5 * curvature, lookahead)) * LANE_POSE_SCALE


def supported_states(episode, dt):
    """Recover older heading telemetry from lateral motion when the vehicle is moving."""
    states = [dict(episode["initial"]), *map(dict, episode["trace"])]
    lateral = np.array([row["ego_lateral_m"] for row in states])
    speed = np.array([row["ego_speed_mps"] for row in states])
    rate = np.gradient(lateral, dt)
    for i, state in enumerate(states):
        if "ego_heading_error_deg" in state:
            state["heading_error_rad"] = np.deg2rad(state["ego_heading_error_deg"])
        elif "heading_error_rad" not in state:
            if i == 0 and "heading_error_rad" in states[1]:
                state["heading_error_rad"] = states[1]["heading_error_rad"]
            elif speed[i] > 1.5:
                state["heading_error_rad"] = np.arcsin(np.clip(rate[i] / speed[i], -.65, .65))
    return states


def reconstruct(scene, images, ground_projection):
    images = torch.from_numpy(images)
    depth, probabilities = scene.surfaces(images)
    semantics = scene.surface_semantics(images, depth, probabilities, ground=ground_projection)
    return (lane_volume(semantics) * 255).round().byte().numpy()


def surround_samples(scene, capture, ground_projection):
    report = json.loads((capture / "capture.json").read_text())
    if tuple(report["views"]) != policy_camera_names(MODEL_Y_2025):
        raise ValueError(f"{capture} must contain the full exterior camera rig in policy order.")
    rows = report["poses"]
    with np.load(capture / "poses.npz", allow_pickle=False) as data:
        images = data["rgb"]
    if len(images) != len(rows):
        raise ValueError(f"Capture frames and labels differ in length in {capture}.")
    for start in range(0, len(images), 4):
        end = start + 4
        evidence = reconstruct(scene, images[start:end], ground_projection)
        for sample, row in zip(evidence, rows[start:end], strict=True):
            yield sample, np.asarray(row["lane_pose"]) * LANE_POSE_SCALE, row


@torch.inference_mode()
def collect(scene, root, ground_projection, captures=()):
    evidence, labels, seeds, records = [], [], [], []
    for path in sorted(root.rglob("lane-*-cameras.npz")):
        report_path = path.with_name("report.json")
        if not report_path.is_file():
            continue
        report = json.loads(report_path.read_text())
        for row in report["results"]:
            if path.name != f"lane-{row['controller']}-{row['seed']}-cameras.npz":
                continue
            trace = row["trace"]
            if not trace or "ego_route_angle_rad" not in trace[0]:
                continue
            states = supported_states(row, report["dt_s"])
            count = 0
            with np.load(path, allow_pickle=False) as data:
                selected = [(rgb, int(tick)) for rgb, tick in zip(data["rgb"], data["ticks"], strict=True)
                            if abs(states[tick]["ego_lateral_m"]) <= 1.45
                            and abs(states[tick].get("heading_error_rad", np.inf)) <= .27]
                for start in range(0, len(selected), 4):
                    images, ticks = zip(*selected[start:start + 4], strict=True)
                    evidence.extend(reconstruct(scene, np.stack(images), ground_projection))
                    labels.extend(target(states[tick]) for tick in ticks)
                    seeds.extend([row["seed"]] * len(ticks))
                    count += len(ticks)
            records.append({"file": str(path.relative_to(root)), "seed": row["seed"], "exposures": count})
            print(records[-1], flush=True)
    for capture in captures:
        counts = {}
        for sample, label, row in surround_samples(scene, capture, ground_projection):
            group = -(1 + row["road_id"])  # Keep annotated road IDs distinct from driving seeds.
            evidence.append(sample)
            labels.append(label)
            seeds.append(group)
            counts[group] = counts.get(group, 0) + 1
        records.extend({"file": str(capture), "seed": group, "exposures": count} for group, count in counts.items())
    if not evidence:
        raise ValueError("No labelled camera recordings were found.")
    return dict(evidence=np.stack(evidence), targets=np.asarray(labels, dtype=np.float32), seed=np.asarray(seeds)), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("--ground-projection", action="store_true")
    projection.add_argument("--soft-ground-projection", dest="ground_projection", action="store_const", const="soft")
    parser.add_argument("--surround-capture", action="append", type=Path, default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, sources = collect(SemanticDriver(args.checkpoint, "cpu").scene, args.recordings, args.ground_projection,
                            args.surround_capture)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "supervision.npz", ground_projection=args.ground_projection, **data)
    write_json(args.output / "sources.json", {"exposures": len(data["seed"]), "recordings": sources})


if __name__ == "__main__":
    main()
