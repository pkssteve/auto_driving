"""Calibrate the camera depth residual on labelled foreground and road pixels."""

import argparse
import json
from math import log
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import OBSTACLE, VEHICLE
from avlab.semantic_world import SemanticDriver


def recorded(root, *, frames=10):
    for folder in sorted(root.glob("seed-*")):
        data = [np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                for name in ("camera", "depth_cm", "semantic")]
        for i in np.linspace(0, len(data[0]) - 1, min(frames, len(data[0]))).round().astype(int):
            yield tuple(arr[i].copy() for arr in data)


@torch.no_grad()
def collect(scene, samples, sample_indices, rng, *, targeted):
    rows = []
    for rgb, depth_cm, labels in samples:
        image = torch.from_numpy(rgb).unsqueeze(0)
        log_depth = scene.depth.log_depth(image)
        scores = scene.classify(image, log_depth.exp()).softmax(2)
        head = scene.depth_residual
        features = head.refinement_features(image, log_depth, scores, scene.depth.rays)
        logits = head.layers[-1](features).reshape_as(log_depth)
        estimated = (log_depth + 1.5 * logits.tanh()).clamp(log(.25), log(MAX_DEPTH_METERS)).exp()
        coordinates = scene.depth.origins + scene.depth.rays * estimated[0, ..., None]
        x, y, z = coordinates.unbind(-1)
        is_near = (x >= 1.7) & (x < 24) & (y.abs() <= 3.0) & (z >= -.6) & (z <= 3)
        predicted = scores.argmax(2).squeeze(0)
        truth = torch.from_numpy(labels)
        valid = torch.from_numpy(depth_cm.astype(np.float32)).ge(25)
        foreground = valid & ((truth == VEHICLE) | (truth == OBSTACLE))
        ghost = valid & ~foreground & is_near & ((predicted == VEHICLE) | (predicted == OBSTACLE))
        other = valid & ~foreground & ~ghost
        selections = [sample_indices(mask.flatten(), maximum, rng) for mask, maximum in
                      ((foreground, 2048), (ghost, 2048), (other, 2048))]
        index = torch.cat(selections)
        weights = torch.cat([torch.full((len(idx),), weight) for idx, weight in
                             zip(selections, (1.3, 2.0, .75) if targeted else (1.0, 1.0, .80), strict=True)])
        hidden = features.movedim(1, -1).flatten(0, 2)[index]
        base = log_depth.flatten()[index]
        original = logits.flatten()[index]
        expected = torch.from_numpy(depth_cm.astype(np.float32)).flatten()[index].div(100).clamp(.25, MAX_DEPTH_METERS).log()
        protected = foreground.flatten()[index] & (expected >= log(2.25)) & (expected < log(25.0))
        rows.append((hidden, base, original, expected, weights, protected))
    return tuple(torch.cat(values) for values in zip(*rows, strict=True))


@torch.inference_mode()
def check(driver, native, ordinary, diagnose):
    errors = {"vehicle": 0, "obstacle": 0}
    for images, depth, labels in native:
        result = diagnose(driver, images, depth, labels)
        for name in errors:
            errors[name] += result[name]["predicted"]["unconfirmed"]
    depth_error = 0.0
    count = 0
    for rgb, depth, labels in ordinary:
        image = torch.from_numpy(rgb).unsqueeze(0)
        predicted = driver.scene.surfaces(image)[0].squeeze(0)
        reference = torch.from_numpy(depth.astype(np.float32)).div(100).clamp(.25, MAX_DEPTH_METERS)
        truth = torch.from_numpy(labels)
        foreground = ((truth == VEHICLE) | (truth == OBSTACLE)) & (reference < 25)
        depth_error += float((predicted[foreground].log() - reference[foreground].log()).abs().sum())
        count += int(foreground.sum())
    if not count:
        raise ValueError("Depth validation needs labelled foreground within 25 meters.")
    return {"unconfirmed_native_corridor_voxels": errors,
            "recorded_near_foreground_log_depth_mae": depth_error / count,
            "recorded_near_foreground_pixels": count}


def fit(driver, args, native, evaluation, sample_indices, diagnose):
    rng = torch.Generator().manual_seed(41812)
    target = collect(driver.scene, native, sample_indices, rng, targeted=True)
    ordinary = collect(driver.scene, recorded(args.train_recordings), sample_indices, rng, targeted=False)
    validation = list(recorded(args.validation_recordings, frames=8))
    baseline = check(driver, evaluation, validation, diagnose)
    head = driver.scene.depth_residual.layers[-1]
    base_weight, base_bias = head.weight.detach().clone(), head.bias.detach().clone()
    weight = torch.nn.Parameter(torch.zeros_like(base_weight[:, :, 0, 0]))
    bias = torch.nn.Parameter(torch.zeros_like(base_bias))
    optimizer = torch.optim.AdamW((weight, bias), lr=.003)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    protected = ordinary[-1].nonzero().flatten()
    if args.near_weight and not len(protected):
        raise ValueError("Near-foreground preservation needs recorded positive examples.")
    report = {"baseline": baseline, "epochs": [], "near_foreground_weight": args.near_weight}
    best = sum(baseline["unconfirmed_native_corridor_voxels"].values())
    best_unconstrained = best
    for epoch in range(1, args.epochs + 1):
        for _ in range(48):
            choices = [torch.randint(len(bank[0]), (1024,), generator=rng) for bank in (target, ordinary)]
            if args.near_weight:
                near = protected[torch.randint(len(protected), (768,), generator=rng)]
                choices[1] = torch.cat((choices[1], near))
            hidden, log_depth, correction, reference, importance = (
                torch.cat([bank[i][pick] for bank, pick in zip((target, ordinary), choices, strict=True)])
                for i in range(5))
            final = log_depth + 1.5 * (correction + F.linear(hidden, weight, bias).flatten()).tanh()
            final = final.clamp(log(.25), log(MAX_DEPTH_METERS))
            loss = (F.smooth_l1_loss(final, reference, reduction="none", beta=.3) * importance).mean()
            prior = log_depth + 1.5 * correction.tanh()
            loss += .05 * (prior[1024:] - final[1024:]).square().mean()
            if args.near_weight:
                loss += args.near_weight * (
                    F.smooth_l1_loss(final[2048:], reference[2048:], beta=.25)
                    + .6 * (prior[2048:] - final[2048:]).square().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 4 and epoch != args.epochs:
            continue
        with torch.no_grad():
            head.weight.copy_(base_weight + weight[:, :, None, None])
            head.bias.copy_(base_bias + bias)
        result = check(driver, evaluation, validation, diagnose)
        result["epoch"] = epoch
        preserved = result["recorded_near_foreground_log_depth_mae"] <= baseline["recorded_near_foreground_log_depth_mae"] * 1.10
        result["preserved_reference_depth_error"] = preserved
        errors = sum(result["unconfirmed_native_corridor_voxels"].values())
        report["epochs"].append(result)
        if errors < best_unconstrained:
            best_unconstrained = errors
            report["lowest_error_epoch_before_preservation_check"] = epoch
            payload["scene"] = driver.scene.state_dict()
            torch.save(payload, args.output / "lowest-error-probe.pt")
        if preserved and errors < best:
            best = errors
            report["selected_epoch"] = epoch
            payload["scene"] = driver.scene.state_dict()
            pending = args.output / "candidate.pending.pt"
            torch.save(payload, pending)
            pending.replace(args.output / "candidate.pt")
        write_json(args.output / "training.json", report)
        print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "capture", "train-recordings", "validation-recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--validation-ticks", type=int, nargs="+", required=True)
    parser.add_argument("--validation-progress", type=float, nargs="+", default=[])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--near-weight", type=float, default=4.0,
                        help="Relative preservation weight for recorded foreground from 2.25 to 25 meters.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if not np.isfinite(args.near_weight) or args.near_weight < 0:
        parser.error("--near-weight must be finite and nonnegative.")
    poses = json.loads((args.capture / "capture.json").read_text())["poses"]
    with np.load(args.capture / "supervision.npz", allow_pickle=False) as archive:
        samples = list(zip(*(archive[key] for key in ("rgb", "depth_cm", "semantic")), strict=True))
    training, evaluation = [], []
    for pose, entry in zip(poses, samples, strict=True):
        selected = pose.get("replay_tick") in args.validation_ticks or pose.get("reference_progress_m") in args.validation_progress
        (evaluation if selected else training).append(entry)
    if not training or not evaluation:
        parser.error("The native capture needs disjoint training and validation poses.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    driver = SemanticDriver(args.checkpoint, "cpu")
    if driver.scene.depth_residual is None:
        parser.error("Depth calibration needs a checkpoint with a camera depth residual.")
    sample = runpy.run_path(str(Path(__file__).with_name("train-foreground-calibration.py")))["random_part"]
    diagnose = runpy.run_path(str(Path(__file__).with_name("diagnose-foreground.py")))["diagnose"]
    fit(driver, args, training, evaluation, sample, diagnose)


if __name__ == "__main__":
    main()
