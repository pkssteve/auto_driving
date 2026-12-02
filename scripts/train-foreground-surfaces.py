"""Train foreground class and depth calibration from synchronized camera observations."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.foreground_surfaces import FOREGROUND_CLASSES, FOREGROUND_SURFACES, OBSTACLE_SURFACES, ForegroundSurfaces
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER
from avlab.semantic_world import SemanticDriver


def recorded_samples(root, limit):
    for directory in sorted(root.glob("seed-*")):
        arrays = [np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                  for name in ("camera", "depth_cm", "semantic")]
        for index in np.linspace(0, len(arrays[0]) - 1, min(len(arrays[0]), limit)).round().astype(int):
            yield tuple(array[index].copy() for array in arrays)


@torch.no_grad()
def camera_data(scene, sample):
    rgb, depth, labels = sample
    images = torch.from_numpy(rgb).unsqueeze(0)
    depth_m, probabilities = scene.surfaces(images)
    hidden = scene.foreground_inputs(images, depth_m, probabilities)
    measured = torch.from_numpy(depth.astype(np.float32)).unsqueeze(0).div(100).clamp(.25, MAX_DEPTH_METERS)
    return hidden, probabilities.movedim(2, -1), depth_m, measured, torch.from_numpy(labels).unsqueeze(0).long()


def subsample(mask, limit, rng):
    selected = mask.nonzero().flatten()
    return selected[torch.randperm(len(selected), generator=rng)[:limit]] if len(selected) > limit else selected


def training_data(scene, samples, rng, selected_classes, *, prioritize_obstacles=False):
    bank = []
    foreground = torch.tensor(selected_classes)
    for sample in samples:
        features, scores, inferred_depth, truth_depth, target = camera_data(scene, sample)
        estimated, target = scores.argmax(-1).flatten(), target.flatten()
        valid = target < len(CLASSES)
        actual = torch.isin(target, foreground) & valid
        inferred = torch.isin(estimated, foreground)
        extra = subsample(~actual & inferred & valid, 1650, rng)
        negatives = subsample(~actual & ~inferred & valid, 850, rng)
        road_obstacle = torch.zeros_like(actual)
        if prioritize_obstacles:
            points = scene.depth.origins + scene.depth.rays * truth_depth.unsqueeze(-1)
            x, y, z = points.flatten(0, -2).unbind(-1)
            road_obstacle = (target == OBSTACLE) & (x >= 2.25) & (x < 22.) & (y.abs() <= 2.) & (z >= -.5) & (z < 2.25)
        picks = torch.cat((*(subsample((target == category) & ~road_obstacle, 1000, rng)
                            for category in selected_classes), subsample(road_obstacle, 1800, rng), extra, negatives))
        if len(picks):
            bank.append((features.flatten(0, -2)[picks], scores.flatten(0, -2)[picks],
                         inferred_depth.flatten()[picks], truth_depth.flatten()[picks], target[picks],
                         (actual | inferred)[picks], road_obstacle[picks]))
    if not bank:
        raise ValueError("No valid foreground training samples.")
    return tuple(torch.cat(items) for items in zip(*bank, strict=True))


def evaluation_data(scene, samples, corridor):
    bank = []
    for sample in samples:
        features, scores, depth, measured, target = camera_data(scene, sample)
        truth = scene.project(measured, torch.where(target < len(CLASSES), target, OTHER))
        bank.append((features, scores, depth, corridor(truth)[:, list(FOREGROUND_CLASSES)].gt(0), measured, target))
    if not bank:
        raise ValueError("No valid foreground validation scenes.")
    return bank


@torch.no_grad()
def evaluate(scene, samples, corridor, model=None):
    counts = torch.zeros((len(FOREGROUND_CLASSES), 4), dtype=torch.long)
    obstacle_depth_error = 0.
    obstacle_depth_examples = 0
    for features, scores, depth, truth, measured, targets in samples:
        confidence, labels = scores.max(-1)
        volume = scene.project(depth, labels, confidence)
        obstacle_depth = depth
        for calibration in (scene.foreground, model):
            if calibration is None:
                continue
            logits, calibrated = calibration(features, scores, depth)
            confidence, labels = logits.softmax(-1).max(-1)
            corrected = scene.project(calibrated, labels, confidence)
            selected = calibration.classes()
            volume[:, selected] = corrected[:, selected]
            if OBSTACLE in selected:
                obstacle_depth = calibrated
        known = (targets == OBSTACLE) & (measured < MAX_DEPTH_METERS - .1)
        obstacle_depth_examples += int(known.sum())
        obstacle_depth_error += float((obstacle_depth[known] - measured[known]).abs().sum())
        estimate = corridor(volume)[:, list(FOREGROUND_CLASSES)].gt(0)
        neighbors = F.max_pool3d(estimate.float(), 3, stride=1, padding=1).bool()
        dimensions = (0, 2, 3, 4)
        counts += torch.stack((truth.sum(dimensions), (truth & estimate).sum(dimensions),
                               (estimate & ~truth).sum(dimensions), (truth & neighbors).sum(dimensions)), dim=-1)
    result = {CLASSES[category]: dict(reference_cells=truth, true_positive_cells=correct, unconfirmed_cells=extra,
                                      recall_within_one_cell=near / truth if truth else None)
              for category, (truth, correct, extra, near) in zip(FOREGROUND_CLASSES, counts.tolist(), strict=True)}
    result[CLASSES[OBSTACLE]].update(depth_examples=obstacle_depth_examples,
                                    depth_mae_m=obstacle_depth_error / obstacle_depth_examples
                                    if obstacle_depth_examples else None)
    return result


def preserved(before, after):
    for category, counts in before.items():
        recall = counts["recall_within_one_cell"]
        if recall is not None and after[category]["recall_within_one_cell"] < recall - .05:
            return False
    return True


def native_capture(path):
    poses = json.loads((path / "capture.json").read_text())["poses"]
    with np.load(path / "supervision.npz", allow_pickle=False) as data:
        records = list(zip(*(data[key] for key in ("rgb", "depth_cm", "semantic")), strict=True))
    if len(records) != len(poses):
        raise ValueError("Capture arrays and pose metadata must have the same length.")
    return poses, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "capture", "train-recordings", "validation-recordings", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--holdout-ticks", nargs="+", type=int, required=True)
    parser.add_argument("--test-ticks", nargs="+", type=int, default=[])
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--depth-weight", type=float, default=.65)
    parser.add_argument("--label-weight", type=float, default=1.)
    parser.add_argument("--class", dest="classes", choices=[CLASSES[k] for k in FOREGROUND_CLASSES],
                        action="append", help="Select the foreground classes to recalibrate.")
    parser.add_argument("--independent-obstacle", action="store_true",
                        help="Train a dedicated obstacle calibration alongside the existing vehicle calibration.")
    parser.add_argument("--obstacle-capture", type=Path, action="append", default=[],
                        help="Include synchronized captures of obstacles in the driving corridor.")
    args = parser.parse_args()
    if args.steps < 40 or min(args.depth_weight, args.label_weight) < 0 or not (
            args.depth_weight or args.label_weight):
        parser.error("Specify at least 40 steps and at least one positive loss weight.")
    torch.set_num_threads(1)
    torch.manual_seed(47229)
    rng = torch.Generator().manual_seed(47230)
    corridor = runpy.run_path(str(Path(__file__).with_name("diagnose-foreground.py")))["corridor"]
    driver = SemanticDriver(args.checkpoint, "cpu")
    scene = driver.scene
    if scene.obstacles is not None:
        parser.error("Start with a checkpoint before independent obstacle calibration.")
    if scene.foreground is not None and not args.independent_obstacle:
        parser.error("Start with a checkpoint without foreground calibration.")
    if args.independent_obstacle and args.classes and args.classes != [CLASSES[OBSTACLE]]:
        parser.error("The independent obstacle calibration selects only the obstacle class.")
    if args.obstacle_capture and not args.independent_obstacle:
        parser.error("Obstacle capture weighting requires the independent obstacle calibration.")
    poses, records = native_capture(args.capture)
    heldout = set(args.holdout_ticks)
    test = set(args.test_ticks)
    if heldout & test:
        parser.error("Validation and test ticks must be disjoint.")
    if not (heldout | test).issubset({row.get("replay_tick") for row in poses}):
        parser.error("Some held-out ticks are missing from the capture.")
    pairs = [(record, row.get("replay_tick")) for record, row in zip(records, poses, strict=True)]
    training = [record for record, tick in pairs if tick not in heldout | test]
    validation = [record for record, tick in pairs if tick in heldout]
    selected_classes = (OBSTACLE,) if args.independent_obstacle else tuple(
        k for k in FOREGROUND_CLASSES if args.classes is None or CLASSES[k] in args.classes)
    native = training_data(scene, training, rng, selected_classes, prioritize_obstacles=args.independent_obstacle)
    archived = training_data(scene, recorded_samples(args.train_recordings, 8), rng, selected_classes,
                             prioritize_obstacles=args.independent_obstacle)
    obstacle_records = [record for path in args.obstacle_capture for record in native_capture(path)[1]]
    sources = [native, archived]
    if obstacle_records:
        sources.append(training_data(scene, obstacle_records, rng, selected_classes, prioritize_obstacles=True))
    native_val = evaluation_data(scene, validation, corridor)
    preserve_val = evaluation_data(scene, recorded_samples(args.validation_recordings, 7), corridor)
    baseline_native = evaluate(scene, native_val, corridor)
    baseline_archive = evaluate(scene, preserve_val, corridor)
    report = {"holdout_ticks": args.holdout_ticks, "test_ticks": args.test_ticks,
              "depth_weight": args.depth_weight, "label_weight": args.label_weight,
              "classes": [CLASSES[k] for k in selected_classes],
              "independent_obstacle": args.independent_obstacle,
              "native_training_poses": len(training), "native_validation_poses": len(native_val),
              "additional_obstacle_poses": len(obstacle_records),
              "archived_validation_exposures": len(preserve_val),
              "baseline": {"native": baseline_native, "archived": baseline_archive}, "checkpoints": []}
    args.output.mkdir(parents=True, exist_ok=False)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ForegroundSurfaces(scene.foreground_feature_count)
    model.enabled[:] = torch.tensor([k in selected_classes for k in FOREGROUND_CLASSES])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.002)
    class_weights = torch.ones(len(CLASSES))
    class_weights[list(FOREGROUND_CLASSES)] = torch.tensor([2.7, 2.1])
    def objective(native_counts, archive_counts):
        if args.independent_obstacle:
            key = CLASSES[OBSTACLE]
            native_error = native_counts[key]["unconfirmed_cells"] / len(native_val)
            archive_error = archive_counts[key]["unconfirmed_cells"] / len(preserve_val)
            archive_depth = archive_counts[key]["depth_mae_m"] or 0.
            return native_error + .6 * archive_error + .35 * archive_depth
        return sum(row["unconfirmed_cells"] for row in native_counts.values())

    best = objective(baseline_native, baseline_archive)
    for step in range(1, args.steps + 1):
        selected = [torch.randint(len(bank[0]), (1536,), generator=rng) for bank in sources]
        features, scores, depth, measured, classes, near, road_obstacle = [
            torch.cat([part[indices] for part, indices in zip(parts, selected, strict=True)])
            for parts in zip(*sources, strict=True)
        ]
        logits, calibrated = model(features, scores, depth)
        valid_range = near & (measured < MAX_DEPTH_METERS - .1)
        if args.independent_obstacle and obstacle_records:
            label = F.cross_entropy(logits, classes, weight=class_weights, reduction="none")
            importance = 1. + 4. * road_obstacle
            loss = args.label_weight * (label * importance).mean() / importance.mean()
        else:
            loss = args.label_weight * F.cross_entropy(logits, classes, weight=class_weights)
        if args.depth_weight and valid_range.any():
            error = F.smooth_l1_loss(calibrated[valid_range].log(), measured[valid_range].log(),
                                     beta=.25, reduction="none")
            if args.independent_obstacle and obstacle_records:
                weights = torch.where(road_obstacle[valid_range], 15., 1.)
                loss += args.depth_weight * (error * weights).mean() / weights.mean()
            else:
                loss += args.depth_weight * error.mean()
        loss += .003 * model.layers(features).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 40 != 0 and step != args.steps:
            continue
        output = model.layers[-1]
        weight, bias = output.weight.detach().clone(), output.bias.detach().clone()
        scales = (.15, .35, .65, 1.) if args.independent_obstacle else (1.,)
        for scale in scales:
            with torch.no_grad():
                output.weight.copy_(weight * scale)
                output.bias.copy_(bias * scale)
            native_scores = evaluate(scene, native_val, corridor, model)
            archive_scores = evaluate(scene, preserve_val, corridor, model)
            accepted = preserved(baseline_archive, archive_scores) and preserved(baseline_native, native_scores)
            result = {"step": step, "native": native_scores, "archived": archive_scores, "preserved": accepted}
            if args.independent_obstacle:
                result["residual_scale"] = scale
            report["checkpoints"].append(result)
            ghosts = objective(native_scores, archive_scores)
            if accepted and ghosts < best:
                best = ghosts
                report["selected_step"] = step
                if args.independent_obstacle:
                    report["selected_residual_scale"] = scale
                field, version, prefix = (("obstacle_surfaces", OBSTACLE_SURFACES, "obstacles")
                                          if args.independent_obstacle
                                          else ("foreground_surfaces", FOREGROUND_SURFACES, "foreground"))
                payload[field] = version
                payload["scene"].update({f"{prefix}.{name}": array for name, array in model.state_dict().items()})
                pending = args.output / "candidate.pending.pt"
                torch.save(payload, pending)
                pending.replace(args.output / "candidate.pt")
            print(result, flush=True)
        write_json(args.output / "training.json", report)
    if test and "selected_step" in report:
        test_data = evaluation_data(scene, (record for record, tick in pairs if tick in test), corridor)
        selected_scene = SemanticDriver(args.output / "candidate.pt", "cpu").scene
        candidate = selected_scene.obstacles if args.independent_obstacle else selected_scene.foreground
        report["test"] = {"baseline": evaluate(scene, test_data, corridor),
                          "candidate": evaluate(scene, test_data, corridor, candidate)}
        write_json(args.output / "training.json", report)
        print({"test": report["test"]}, flush=True)


if __name__ == "__main__":
    main()
