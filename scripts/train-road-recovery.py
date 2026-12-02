"""Fit a road-plane feature stream for the shared three-action driving policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import IMAGE_SHAPE, MODEL_Y_2025, policy_camera_names
from avlab.lane_steering import (
    LANE_VIEWS, MAX_LANE_ANGLE, ROAD_HIDDEN_COUNT, LaneAngleModel, LaneProjection,
    encode_road_surface,
)
from avlab.metrics import write_json
from avlab.route_control import route_steering
from avlab.semantic_world import ROAD_CONTEXT, STEERING_CONTEXT, SemanticDriver


def load_poses(folder):
    capture = json.loads((folder / "capture.json").read_text())
    if tuple(capture["views"]) != LANE_VIEWS:
        raise ValueError("Use synchronized front main and bumper RGB views.")
    poses = capture["poses"]
    with np.load(folder / "poses.npz", allow_pickle=False) as saved:
        rgb = saved["rgb"]
    if rgb.shape != (len(poses), len(LANE_VIEWS), *IMAGE_SHAPE):
        raise ValueError("Pose metadata must align with the RGB view pairs.")
    if any(row["split"] not in ("train", "validation") for row in poses):
        raise ValueError("Unknown capture split.")
    train = np.array([row["split"] == "train" for row in poses])
    train_roads = {row["road_id"] for row, belongs in zip(poses, train, strict=True) if belongs}
    validation_roads = {row["road_id"] for row, belongs in zip(poses, train, strict=True) if not belongs}
    if not train_roads or not validation_roads or train_roads & validation_roads:
        raise ValueError("Roads must belong to exactly one nonempty split.")
    projection = LaneProjection()
    names = policy_camera_names(MODEL_Y_2025)
    pair_index = [names.index(view) for view in LANE_VIEWS]
    rig = np.zeros((len(names), *IMAGE_SHAPE), dtype=np.uint8)
    planes = []
    for pair in rgb:
        rig[pair_index] = pair
        planes.append(projection(rig))
    angles = torch.tensor([row["target_angle_rad"] for row in poses])
    centered = torch.tensor([row["lateral_m"] == row["heading_deg"] == 0 for row in poses])
    if not torch.isfinite(angles).all():
        raise ValueError("Pose targets must have finite angles.")
    return (torch.from_numpy(np.stack(planes)), angles, centered,
            torch.from_numpy(train), sorted(train_roads), sorted(validation_roads))


def action(model, plane):
    features = encode_road_surface(model.features, plane)
    return model.angle[:3](features).squeeze(-1).tanh()


@torch.no_grad()
def measure(model, planes, angles, centered):
    targets = np.clip(route_steering(angles.numpy()), -.75, .75)
    predicted = action(model, planes).numpy()
    error = np.abs(targets - predicted)
    strong = np.abs(targets) >= .06
    return {
        "frames": len(targets),
        "steering_mae": float(error.mean()),
        "centered_mae": float(error[centered.numpy()].mean()) if centered.any() else None,
        "correct_direction": int((np.sign(targets[strong]) == np.sign(predicted[strong])).sum()),
        "direction_count": int(strong.sum()),
    }


def extend_policy(payload, model):
    # Merge the learned road features into the same network as the existing
    # semantic features. The road block initially contributes only to steering.
    policy = payload["policy"]
    first, last = model.angle[0], model.angle[2]
    policy["head.0.weight"] = torch.block_diag(policy["head.0.weight"], first.weight.detach())
    policy["head.0.bias"] = torch.cat((policy["head.0.bias"], first.bias.detach()))
    output = F.pad(policy["head.2.weight"], (0, ROAD_HIDDEN_COUNT))
    output[0, -ROAD_HIDDEN_COUNT:] = last.weight[0].detach()
    policy["head.2.weight"] = output
    policy["head.2.bias"][0] += last.bias[0].detach()
    payload["road_context"] = ROAD_CONTEXT
    payload["road_encoder"] = model.features.state_dict()


def validation_score(stats):
    return stats["steering_mae"] + .3 * (stats["centered_mae"] or 0)


@torch.no_grad()
def fit_steering_readout(model, planes, angles, centered, train):
    """Adjust the last steering weights toward the new road labels."""
    features = model.angle[:2](encode_road_surface(model.features, planes[train])).double()
    design = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
    targets = (1.1 * angles[train]).clamp(-.75, .75).double().atanh()
    readout = model.angle[2]
    original = torch.cat((readout.weight[0], readout.bias)).double()
    gram = design.T @ design
    shift = design.T @ (targets - design @ original)
    identity = torch.eye(len(original), dtype=design.dtype)
    baseline = measure(model, planes[~train], angles[~train], centered[~train])
    candidates = []
    best_weights, best_stats, best_penalty = original, baseline, None
    for penalty in (.1, .3, 1, 3, 10, 30, 100):
        weights = original + torch.linalg.solve(gram + penalty * identity, shift)
        readout.weight[0].copy_(weights[:-1])
        readout.bias.copy_(weights[-1:])
        stats = measure(model, planes[~train], angles[~train], centered[~train])
        candidates.append({"l2_penalty": penalty, **stats})
        if validation_score(stats) < validation_score(best_stats):
            best_weights, best_stats, best_penalty = weights, stats, penalty
    readout.weight[0].copy_(best_weights[:-1])
    readout.bias.copy_(best_weights[-1:])
    return {
        "camera_initialization_validation": baseline,
        "readout_candidates": candidates,
        "selected_l2_penalty": best_penalty,
        "selected_validation": best_stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "camera-init", "poses", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if base.get("steering_context") != STEERING_CONTEXT or base.get("road_context") or base.get("lane_steering"):
        parser.error("Use an existing wheel-angle semantic policy as the source checkpoint.")
    SemanticDriver(args.checkpoint, "cpu")
    planes, angles, centered, train, train_roads, validation_roads = load_poses(args.poses)
    initial = torch.load(args.camera_init, map_location="cpu", weights_only=True)
    model = LaneAngleModel().eval()
    model.load_state_dict(initial["lane_angle"])
    # The prior camera model used an external angle scale. The new actor's
    # output is a steering logit inside the single three-action head.
    with torch.no_grad():
        model.angle[2].weight.mul_(1.1 * MAX_LANE_ANGLE)
        model.angle[2].bias.mul_(1.1 * MAX_LANE_ANGLE)
    result = fit_steering_readout(model, planes, angles, centered, train)
    args.output.mkdir(parents=True, exist_ok=False)
    extend_policy(base, model)
    torch.save(base, args.output / "road-recovery.pt")
    SemanticDriver(args.output / "road-recovery.pt", "cpu")
    result.update(training_roads=train_roads, validation_roads=validation_roads, training_frames=int(train.sum()))
    write_json(args.output / "training.json", result)
    print(f"Selected readout penalty {result['selected_l2_penalty']}, validation {result['selected_validation']}",
          flush=True)


if __name__ == "__main__":
    main()
