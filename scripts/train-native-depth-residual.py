"""Fit the camera depth readout while preserving other reconstructed surfaces."""

import argparse
from copy import deepcopy
from math import log
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import CENTERLINE, OBSTACLE, ROAD, VEHICLE
from avlab.semantic_world import SemanticDriver


def predict(head, features, original, context):
    shift = F.linear(features, head.weight.flatten(1), head.bias).flatten()
    return (original + (shift + context).tanh() * 1.5).clamp(log(.25), log(MAX_DEPTH_METERS))


@torch.no_grad()
def samples(scene, records, rng, subsample):
    residual = scene.depth_residual
    for rgb, centimeters, tags in records:
        image = torch.from_numpy(rgb)[None]
        unc = scene.depth.log_depth(image)
        probs = scene.classify(image, unc.exp()).softmax(2)
        features = residual.refinement_features(image, unc, probs, scene.depth.rays)
        context = torch.zeros_like(unc)
        if residual.context_gate is not None:
            weight = residual.context_gate(residual.context_features(features)).sigmoid()
            context = weight[:, :, None, None] * residual.context_adjustment(features).reshape(unc.shape)
        features = features.movedim(1, -1).reshape(-1, features.shape[1])
        expected = residual(image, unc, probs, scene.depth.rays).flatten()
        actual = predict(residual.layers[-1], features, unc.flatten(), context.flatten())
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=0.)
        measured = torch.from_numpy(np.asarray(centimeters, dtype=np.float32))[None] / 100
        labels = torch.from_numpy(tags).flatten()
        rays = scene.depth.origins + scene.depth.rays * measured.unsqueeze(-1)
        forward, lateral, height = rays.reshape(-1, 3).T
        distance = measured.flatten()
        known = (distance >= .25) & (distance <= 25.) & (labels < 255)
        obstacle = known & (labels == OBSTACLE)
        in_front = obstacle & forward.ge(2.25) & forward.lt(22.) & lateral.abs().le(2.) & height.ge(-.5) & height.lt(2.25)
        protect = known & ~obstacle
        groups = (in_front, obstacle & ~in_front, protect)
        if subsample:
            pick = torch.cat([subsample(mask, count, rng) for mask, count in zip(groups, (450, 800, 1500), strict=True)])
        else:
            pick = known.nonzero().flatten()
        category = torch.stack((*groups, known & (labels >= ROAD) & (labels <= CENTERLINE), known & (labels == VEHICLE)))
        yield features[pick], unc.flatten()[pick], context.flatten()[pick], distance[pick], category[:, pick].T, expected[pick]


@torch.no_grad()
def error(head, batch):
    features, uncorrected, context, truth, category, _ = batch
    delta = (predict(head, features, uncorrected, context).exp() - truth).abs()
    return {name: {"pixels": int(mask.sum()), "mae_m": float(delta[mask].mean()) if mask.any() else None}
            for name, mask in zip(("corridor_obstacle", "other_obstacle", "other_surfaces", "road", "vehicle"),
                                  category.T, strict=True)}


def load(helper, archives, native, limit):
    return [sample for path in archives for sample in helper["recorded_samples"](path, limit)] + [
           sample for path in native for sample in helper["native_capture"](path)[1]]


def concatenate(chunks):
    return tuple(torch.cat(column) for column in zip(*chunks, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for split in ("train-archive", "validation-archive", "train-native", "validation-native", "held-native"):
        parser.add_argument(f"--{split}", type=Path, action="append", default=[])
    args = parser.parse_args()
    paths = (*args.train_archive, *args.validation_archive, *args.train_native, *args.validation_native, *args.held_native)
    if len({path.resolve() for path in paths}) != len(paths) or not args.held_native:
        parser.error("Use disjoint input directories and supply at least one held native capture.")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(29690)
    helper = runpy.run_path(str(Path(__file__).with_name("train-foreground-surfaces.py")))
    train = load(helper, args.train_archive, args.train_native, 10)
    validation = load(helper, args.validation_archive, args.validation_native, 10)
    if not train or not validation:
        parser.error("Supply both training and validation data.")
    driver = SemanticDriver(args.checkpoint, "cpu")
    scene = driver.scene
    if scene.depth_residual is None:
        parser.error("This experiment requires a camera depth residual checkpoint.")
    head = scene.depth_residual.layers[-1]
    preservation = deepcopy(head.state_dict())
    training = concatenate(samples(scene, train, rng, helper["subsample"]))
    valid = concatenate(samples(scene, validation, rng, None))
    features, uncorrected, context, truth, group, original = training
    targets = truth.log()
    focus = group[:, 0].nonzero().flatten()
    ordinary = group[:, 2].nonzero().flatten()
    if not len(focus) or not len(ordinary) or not valid[4][:, 0].any() or not valid[4][:, 3].any():
        parser.error("Both splits need corridor obstacles and non-obstacle surfaces.")
    visual = runpy.run_path(str(Path(__file__).with_name("refine-obstacle-reconstruction.py")))["evaluate"]
    corridor = runpy.run_path(str(Path(__file__).with_name("diagnose-foreground.py")))["corridor"]
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = error(head, valid)
    baseline_voxels = visual(driver, validation, corridor)
    result = {"parent": str(args.checkpoint), "train_captures": len(train), "validation_captures": len(validation),
              "baseline": baseline, "baseline_voxels": baseline_voxels, "rounds": [], "selected": None}
    selected, selected_score = None, float("inf")
    for strength in (.20, .65):
        head.load_state_dict(preservation)
        head.requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.0012, weight_decay=.001)
        rng.manual_seed(29693)
        for step in range(1, 241):
            in_corridor = focus[torch.randint(len(focus), (512,), generator=rng)]
            surround = ordinary[torch.randint(len(ordinary), (768,), generator=rng)]
            indices = torch.cat((in_corridor, surround))
            output = predict(head, features[indices], uncorrected[indices], context[indices])
            fit = F.smooth_l1_loss(output[:512], targets[in_corridor], beta=.16)
            preserve = F.smooth_l1_loss(output[512:], original[surround], beta=.10)
            fitting_ordinary = F.smooth_l1_loss(output[512:], targets[surround], beta=.16)
            loss = fit + strength * preserve + .12 * fitting_ordinary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (120, 240):
                continue
            errors = error(head, valid)
            voxels = visual(driver, validation, corridor)
            score = errors["corridor_obstacle"]["mae_m"]
            safeguards = {name: errors[name]["mae_m"] <= baseline[name]["mae_m"] * 1.03
                          for name in ("road", "vehicle", "other_surfaces") if baseline[name]["pixels"]}
            for level, initial in baseline_voxels.items():
                current = voxels[level]
                safeguards[f"voxel_support_{level}"] = current["near_truth_voxels"] >= initial["near_truth_voxels"]
                safeguards[f"unsupported_voxels_{level}"] = (
                    current["unsupported_beyond_one_voxel"] <= initial["unsupported_beyond_one_voxel"] * 1.05)
            accepted = score <= baseline["corridor_obstacle"]["mae_m"] - .05 and all(safeguards.values())
            row = {"preservation_weight": strength, "steps": step, "depth": errors, "voxels": voxels,
                   "checks": safeguards, "accepted": accepted}
            result["rounds"].append(row)
            if accepted and score < selected_score:
                selected, selected_score = deepcopy(head.state_dict()), score
                result["selected"] = {"preservation_weight": strength, "steps": step}
            write_json(args.output / "training.json", result)
            print(row, flush=True)
    held = {}
    for path in args.held_native:
        _, independent = helper["native_capture"](path)
        batch = concatenate(samples(scene, independent, rng, None))
        held[str(path)] = {}
        for name, weights in (("before", preservation), ("after", selected or preservation)):
            head.load_state_dict(weights)
            held[str(path)][name] = {"depth": error(head, batch), "voxels": visual(driver, independent, corridor)}
    result["held"] = held
    write_json(args.output / "training.json", result)
    if selected:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        payload["scene"] = scene.state_dict()
        torch.save(payload, args.output / "candidate.pt")


if __name__ == "__main__":
    main()
