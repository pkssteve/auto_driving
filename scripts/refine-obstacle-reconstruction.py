"""Refine an existing obstacle calibration and evaluate it in the deployed 3D pipeline."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER
from avlab.semantic_world import SemanticDriver


@torch.inference_mode()
def evaluate(driver, records, corridor):
    scene = driver.scene
    truth_count = exposures = 0
    thresholds = (36, 72)
    secondary = np.zeros((len(thresholds), 4), dtype=np.int64)
    for rgb, depth_cm, tags in records:
        images = torch.from_numpy(rgb).unsqueeze(0)
        depth, probabilities = scene.surfaces(images)
        geometry = scene.depth.reconstruct(depth)
        reconstruction = scene.surface_semantics(
            images, depth, probabilities, geometry=geometry, ground=driver.voxel_ground_projection)
        reference = torch.from_numpy(depth_cm.astype(np.float32)).unsqueeze(0).div(100).clamp(.25, MAX_DEPTH_METERS)
        labels = torch.from_numpy(tags).long().unsqueeze(0)
        reference = scene.project(reference, torch.where(labels < len(CLASSES), labels, OTHER))
        truth = corridor(reference)[:, OBSTACLE] > 0
        estimated = corridor(reconstruction)[:, OBSTACLE]
        truth_count += int(truth.sum())
        exposures += 1
        near_truth = F.max_pool3d(truth.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
        for i, threshold in enumerate(thresholds):
            mask = estimated >= threshold
            margin = F.max_pool3d(mask.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
            secondary[i] += (int(mask.sum()), int((mask & truth).sum()), int((margin & truth).sum()),
                             int((mask & ~near_truth).sum()))
    results = {}
    for i, threshold in enumerate(thresholds):
        predicted_count, exact, near_matches, unsupported = (int(value) for value in secondary[i])
        results[str(threshold)] = {"exposures": exposures, "reference_obstacle_voxels": truth_count,
                                   "predicted_obstacle_voxels": predicted_count, "exact_overlap_voxels": exact,
                                   "unconfirmed_exact_voxels": predicted_count - exact,
                                   "unsupported_beyond_one_voxel": unsupported,
                                   "near_truth_voxels": near_matches,
                                   "recall_within_one_voxel": near_matches / truth_count if truth_count else None}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "held-native"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("training-recordings", "validation-recordings"):
        parser.add_argument(f"--{name}", type=Path, action="append", required=True)
    for name in ("training-native", "validation-native"):
        parser.add_argument(f"--{name}", type=Path, action="append", default=[])
    parser.add_argument("--steps", type=int, default=180)
    args = parser.parse_args()
    if args.steps < 40:
        parser.error("Choose at least 40 refinement steps.")
    if {p.resolve() for p in args.training_recordings} & {p.resolve() for p in args.validation_recordings}:
        parser.error("Training and validation recordings must be distinct.")
    native_paths = (*args.training_native, *args.validation_native, args.held_native)
    if len({p.resolve() for p in native_paths}) != len(native_paths):
        parser.error("Use separate synchronized native captures for training, validation, and held evaluation.")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(58034)
    scripts = Path(__file__).parent
    helper = runpy.run_path(str(scripts / "train-foreground-surfaces.py"))
    corridor = runpy.run_path(str(scripts / "diagnose-foreground.py"))["corridor"]
    driver = SemanticDriver(args.checkpoint, "cpu")
    calibrator = driver.scene.obstacles
    if calibrator is None:
        parser.error("The starting checkpoint needs an existing obstacle calibration.")
    calibrator.requires_grad_(False)
    train = [sample for path in args.training_recordings for sample in helper["recorded_samples"](path, 14)]
    validation = [sample for path in args.validation_recordings for sample in helper["recorded_samples"](path, 12)]
    train.extend(sample for path in args.training_native for sample in helper["native_capture"](path)[1])
    validation.extend(sample for path in args.validation_native for sample in helper["native_capture"](path)[1])
    if not train or not validation:
        parser.error("Provide nonempty training and validation recording directories.")
    bank = helper["training_data"](driver.scene, train, rng, (OBSTACLE,), prioritize_obstacles=True)
    features, scores, depth, measured, labels, _, road_obstacle = bank
    obstacle = labels == OBSTACLE
    depth_valid = obstacle & (measured < MAX_DEPTH_METERS - .1)
    known = (road_obstacle & depth_valid).nonzero().flatten()
    ordinary = (~road_obstacle).nonzero().flatten()
    if not len(known) or not len(ordinary):
        parser.error("Training needs calibrated depth for corridor obstacles and examples from other regions.")

    head = calibrator.layers[-1]
    start = {key: weight.detach().clone() for key, weight in head.state_dict().items()}
    with torch.no_grad():
        original_logits, original_depth = calibrator(features, scores, depth)
    head.requires_grad_(True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    validation_before = evaluate(driver, validation, corridor)
    results = {"validation_before": validation_before, "rounds": [], "train_samples": len(train),
               "validation_samples": len(validation), "corridor_training_pixels": len(known),
               "training_recordings": [str(path) for path in args.training_recordings],
               "validation_recordings": [str(path) for path in args.validation_recordings],
               "training_native": [str(path) for path in args.training_native],
               "validation_native": [str(path) for path in args.validation_native],
               "held_native": str(args.held_native)}
    start_metrics = validation_before["36"]
    capacity = max(1, round(.05 * start_metrics["unconfirmed_exact_voxels"]))
    best = None
    for variant, label_scale, depth_scale in (("labels", 1.5, .35), ("depth", .6, 1.3), ("joint", 1., .7)):
        head.load_state_dict(start)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.00045, weight_decay=.001)
        generator = torch.Generator().manual_seed(58039)
        for step in range(1, args.steps + 1):
            random = ordinary[torch.randint(len(ordinary), (896,), generator=generator)]
            targeted = known[torch.randint(len(known), (384,), generator=generator)]
            sample = torch.cat((random, targeted))
            logits, adjustment = calibrator(features[sample], scores[sample], depth[sample])
            target = labels[sample]
            focused = road_obstacle[sample]
            weight = 1. + 3. * focused + 1. * (target == OBSTACLE)
            label_loss = (F.cross_entropy(logits, target, reduction="none") * weight).sum() / weight.sum()
            valid = depth_valid[sample]
            error = F.smooth_l1_loss(adjustment[valid].log(), measured[sample][valid].log(), beta=.2)
            # Keep calibration on scenery and prior false detections close to the starting model.
            protect = ~focused
            preserve = (logits[protect] - original_logits[sample][protect]).square().mean()
            preserve = preserve + .15 * (adjustment[protect].log() - original_depth[sample][protect].log()).square().mean()
            loss = label_scale * label_loss + depth_scale * error + .40 * preserve
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (args.steps // 2, args.steps):
                continue
            evaluated = evaluate(driver, validation, corridor)
            metric = evaluated["36"]
            accepted = (metric["near_truth_voxels"] > start_metrics["near_truth_voxels"]
                        and metric["unconfirmed_exact_voxels"] <= start_metrics["unconfirmed_exact_voxels"] + capacity
                        and evaluated["72"]["near_truth_voxels"] >= validation_before["72"]["near_truth_voxels"])
            row = {"variant": variant, "step": step, "validation": evaluated, "accepted": accepted}
            results["rounds"].append(row)
            rank = (metric["near_truth_voxels"], -metric["unconfirmed_exact_voxels"])
            if accepted and (best is None or rank > best[0]):
                best = rank, variant, step, {key: value.detach().clone() for key, value in head.state_dict().items()}
            write_json(args.output / "training.json", results)
            print(row, flush=True)

    _, native = helper["native_capture"](args.held_native)
    head.load_state_dict(start)
    results["held_before"] = evaluate(driver, native, corridor)
    if best is not None:
        _, variant, step, end = best
        head.load_state_dict(end)
        results["selected"] = {"variant": variant, "step": step}
        results["held_after"] = evaluate(driver, native, corridor)
        payload["scene"] = driver.scene.state_dict()
    else:
        results["selected"] = None
        results["held_after"] = results["held_before"]
    write_json(args.output / "training.json", results)
    pending = args.output / "candidate.pending"
    torch.save(payload, pending)
    pending.replace(args.output / "candidate.pt")


if __name__ == "__main__":
    main()
