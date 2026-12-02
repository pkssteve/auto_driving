"""Fit a temporal input to the direct semantic pedal policy on recorded CARLA clips."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.pedestrian_training import pedestrian_centers, reconstruct_sequence
from avlab.semantic_world import (
    CORRIDOR_CONTEXT, DEPTH_REFINEMENT, MOTION_CONTEXT, MOTION_FEATURE_COUNT, PEDAL_DECODING,
    SemanticDriver, SemanticPedalPolicy, decode_pedals, pedestrian_motion_features, semantic_metadata,
)
from avlab.surround import _episode_directories, _save_checkpoint


def crossing_labels(depth_cm, labels, scene, interval):
    centers = pedestrian_centers(depth_cm, labels, scene)
    lag = max(1, round(0.75 / interval))
    approach = torch.zeros(len(centers))
    result = torch.zeros(len(centers), dtype=torch.bool)
    for i, center in enumerate(centers):
        x, y = center
        if not 3 <= x <= 16:
            continue
        if abs(y) <= 1.30:
            result[i] = True
        elif i >= lag and abs(y) <= 4:
            approach[i] = (centers[i - lag, 1].abs() - y.abs()) / (interval * lag)
            result[i] = approach[i] >= 0.35 and (abs(y) - 1.30) / approach[i] <= 1.6
    return result


@torch.inference_mode()
def encode_episode(previous, folder, interval, *, augment):
    paths = ("camera", "nav", "depth_cm", "semantic")
    data = [np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in paths]
    rgb, raw_nav, depth, labels = data
    if len({len(field) for field in data}) != 1:
        raise ValueError(f"Unequal recording lengths in {folder}")
    speeds = torch.from_numpy(raw_nav[:, 0].copy()).float()
    risk = crossing_labels(torch.from_numpy(depth.copy()), torch.from_numpy(labels.copy()), previous.scene, interval)
    geometry, semantics, support = reconstruct_sequence(previous.scene, rgb)
    rows = []
    for mirror in (False, True) if augment else (False,):
        gr, cl, pedestrian = (image.flip(-1) for image in (geometry, semantics, support)) if mirror else (geometry, semantics, support)
        # Normal examples use the recorded speed. At positive and negative
        # frames in crossing clips, vary speed without re-rendering the pose.
        conditions = [(torch.arange(len(speeds)), speeds)]
        if risk.any():
            selected = torch.arange(len(speeds))[::2]
            for speed_mps in (2.0, 5.1) if augment else (5.1,):
                conditions.append((selected, torch.full_like(speeds, speed_mps / MAX_SPEED)))
        lag = max(1, round(0.75 / interval))
        for indices, velocity in conditions:
            present = pedestrian[indices]
            initial = pedestrian_motion_features(present)
            motion = initial.clone()
            able = indices >= lag
            recent = indices[able]
            if len(recent):
                elapsed = torch.full((len(recent),), lag * interval)
                travel = (velocity[recent] + velocity[recent - lag]) * 0.5 * MAX_SPEED * elapsed
                motion[able] = pedestrian_motion_features(pedestrian[recent], pedestrian[recent - lag],
                                                           elapsed_s=elapsed, travel_m=travel)
            contexts = []
            for batch in indices.split(24):
                contexts.append(previous.policy.encode_context(gr[batch], cl[batch], velocity[batch]))
            context = torch.cat(contexts)
            original = previous.policy.head(context)
            positive = risk[indices]
            signed = original[:, 1] - original[:, 2]
            # CARLA reference annotation supplies targets only. RGB-derived
            # grid, motion features and measured speed are network inputs.
            signed = torch.where(positive, -0.43 - 0.62 * velocity[indices], signed)
            rows.append((context, motion, initial, original[:, 0], signed, positive, original))
    return rows


def materialize(previous, paths, interval, augment=False):
    examples = [row for path in paths for row in encode_episode(previous, path, interval, augment=augment)]
    return tuple(torch.cat(field) for field in zip(*examples))


def fit(previous, training, validation, args):
    policy = SemanticPedalPolicy(corridor_context=True, motion_context=True)
    policy.encoder.load_state_dict(previous.policy.encoder.state_dict())
    policy.head[2].load_state_dict(previous.policy.head[2].state_dict())
    with torch.no_grad():
        policy.head[0].weight.zero_()
        policy.head[0].weight[:, :-MOTION_FEATURE_COUNT].copy_(previous.policy.head[0].weight)
        policy.head[0].bias.copy_(previous.policy.head[0].bias)
    optimizer = torch.optim.AdamW(policy.head.parameters(), lr=0.00055)
    positives = torch.where(training[5])[0]
    ordinary = torch.where(~training[5])[0]
    if not len(positives) or not validation[5].any():
        raise ValueError("A separate annotated crossing is needed in training and validation.")
    report = {"epochs": [], "training_frames": int(len(training[5])), "training_risk_frames": int(len(positives)),
              "baseline": metrics(validation, validation[-1]),
              "recorded_period_s": args.recorded_period, "history_period_s": round(.75 / args.recorded_period) * args.recorded_period}
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for i in ordinary[torch.randperm(len(ordinary))].split(72):
            j = positives[torch.randint(len(positives), (18,))]
            indices = torch.cat((i, j))
            context, motion, initial, steer, signed, risk, _ = (group[indices] for group in training)
            history = torch.where(torch.rand((len(indices), 1)) < 0.2, initial, motion)
            result = policy.head(torch.cat((context, history), dim=1))
            drive = result[:, 1] - result[:, 2]
            steering_loss = F.smooth_l1_loss(result[:, 0], steer, beta=0.03)
            pedals = F.smooth_l1_loss(drive, signed, reduction="none", beta=0.12)
            loss = 10 * steering_loss + (pedals * torch.where(risk, 1.6, 1.0)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            features, motion, initial, *_ = validation
            scores = metrics(validation, policy.head(torch.cat((features, motion), dim=1)))
            no_history = metrics(validation, policy.head(torch.cat((features, initial), dim=1)))
            row = {"epoch": epoch, "full": scores, "first_frame_only": no_history}
            report["epochs"].append(row)
            quality = (scores["missed_risk_fraction"] + 2 * scores["ordinary_new_brake_fraction"]
                       + 0.65 * scores["risk_brake_mae"] + 0.1 * scores["steering_mae"])
            if quality < best:
                best = quality
                report["selected_epoch"] = epoch
                _save_checkpoint({
                    "metadata": semantic_metadata(), "scene": previous.scene.state_dict(), "policy": policy.state_dict(),
                    "depth_refinement": DEPTH_REFINEMENT, "pedal_decoding": PEDAL_DECODING,
                    "policy_context": CORRIDOR_CONTEXT, "motion_context": MOTION_CONTEXT,
                }, args.output / "motion-pedals.pt")
            write_json(args.output / "report.json", report)
            print(row, flush=True)


def metrics(validation, action):
    _, _, _, steer, target, risk, base = validation
    physical = decode_pedals(action, signed=True)
    base_physical = decode_pedals(base, signed=True)
    braking = physical[:, 2] > 0.10
    new_brake = braking & ~risk & (base_physical[:, 2] <= 0.10)
    return {
        "frames": len(physical), "risk_frames": int(risk.sum()), "risk_brakes": int((braking & risk).sum()),
        "missed_risk_fraction": float((~braking[risk]).float().mean()),
        "risk_brake_mae": float((physical[risk, 2] - (-target[risk] - 0.05).clamp(0, 1)).abs().mean()),
        "ordinary_new_brakes": int(new_brake.sum()),
        "ordinary_new_brake_fraction": float(new_brake.sum() / (~risk).sum()),
        "simultaneous_requests": int(((physical[:, 1] > 0) & (physical[:, 2] > 0)).sum()),
        "steering_mae": float((physical[:, 0] - steer).abs().mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("checkpoint", "train", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--recorded-period", default=0.25, type=float)
    parser.add_argument("--epochs", default=50, type=int)
    args = parser.parse_args()
    if not 0.05 <= args.recorded_period <= 1.5 or args.epochs < 1:
        parser.error("Recording interval and epochs are out of range.")
    torch.set_num_threads(2)
    torch.manual_seed(37430)
    train, valid = (_episode_directories(folder) for folder in (args.train, args.validation))
    if not train or not valid or {path.name for path in train} & {path.name for path in valid}:
        raise ValueError("Use nonempty recordings and disjoint training and validation seeds.")
    previous = SemanticDriver(args.checkpoint, "cpu")
    if not previous.policy.corridor_context or previous.policy.motion_context or previous.scene.depth_residual is None or not previous.signed_pedals:
        raise ValueError("Initialize from the depth-refined signed corridor checkpoint.")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "configuration.json", {
        "train_seeds": [p.name for p in train], "validation_seeds": [p.name for p in valid], "initial": str(args.checkpoint),
    })
    training = materialize(previous, train, args.recorded_period, augment=True)
    validation = materialize(previous, valid, args.recorded_period)
    fit(previous, training, validation, args)


if __name__ == "__main__":
    main()
