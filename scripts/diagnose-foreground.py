"""Separate classification and depth errors in the forward semantic grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import OBSTACLE, VEHICLE
from avlab.semantic_world import SemanticDriver
from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE


def axes(device):
    return tuple(origin + (torch.arange(size, device=device) + .5) * edge
                 for origin, size, edge in zip(GRID_ORIGIN, (GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0]), VOXEL_EDGE))


def corridor(grid):
    x, y, z = axes(grid.device)
    return grid[..., (z >= -.5) & (z < 2.25), :, :][..., (x >= 2.25) & (x < 18), :][..., y.abs() <= 1.5]


@torch.inference_mode()
def diagnose(driver, rgb, depth_cm, labels):
    scene = driver.scene
    images = torch.as_tensor(rgb).unsqueeze(0)
    reference_depth = torch.from_numpy(depth_cm.astype(np.float32)).unsqueeze(0).div(100).clamp(.25, MAX_DEPTH_METERS)
    reference_labels = torch.as_tensor(labels).unsqueeze(0)
    depth, probabilities = scene.surfaces(images)
    confidence, predicted = probabilities.max(2)
    volumes = {
        "predicted": scene.project(depth, predicted, confidence),
        "reference_depth": scene.project(reference_depth, predicted, confidence),
        "reference_labels": scene.project(depth, reference_labels),
        "reference": scene.project(reference_depth, reference_labels),
    }
    if scene.foreground is not None or scene.obstacles is not None:
        volumes["deployed"] = scene.surface_semantics(images, depth, probabilities,
                                                       ground=driver.voxel_ground_projection)
    truth = corridor(volumes["reference"]).gt(0)
    counts = {}
    for name, label in (("vehicle", VEHICLE), ("obstacle", OBSTACLE)):
        expected = truth[:, label]
        counts[name] = {}
        for variant, grid in volumes.items():
            inferred = corridor(grid)[:, label].gt(0)
            counts[name][variant] = {
                "occupied": int(inferred.sum()), "confirmed": int((inferred & expected).sum()),
                "unconfirmed": int((inferred & ~expected).sum()),
            }
        estimate = predicted == label
        correct = reference_labels == label
        counts[name]["image_pixels"] = {"predicted": int(estimate.sum()), "reference": int(correct.sum()),
                                        "true_positive": int((estimate & correct).sum())}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--original-rgb", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    driver = SemanticDriver(args.checkpoint, "cpu")
    poses = json.loads((args.capture / "capture.json").read_text())["poses"]
    previous = {}
    if args.original_rgb:
        with np.load(args.original_rgb, allow_pickle=False) as data:
            previous = dict(zip(data["ticks"], data["rgb"], strict=True))
    rows = []
    with np.load(args.capture / "supervision.npz", allow_pickle=False) as data:
        for pose, rgb, depth, labels in zip(poses, data["rgb"], data["depth_cm"], data["semantic"], strict=True):
            recorded = previous.get(pose.get("replay_tick"))
            difference = None if recorded is None else float(np.abs(rgb.astype(np.int16) - recorded).mean())
            counts = diagnose(driver, rgb, depth, labels)
            row = {**pose, "rgb_mean_absolute_difference": difference, **counts}
            rows.append(row)
            print(row, flush=True)
    write_json(args.output, {"checkpoint": str(args.checkpoint), "poses": rows})


if __name__ == "__main__":
    main()
