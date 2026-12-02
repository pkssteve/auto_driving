"""Learn which obstacle voxels to retain using synchronized simulator labels."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.foreground_surfaces import OBSTACLE_VOXEL_FUSION, ObstacleVoxelFusion
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER, ROAD
from avlab.semantic_world import SemanticDriver
from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE


@torch.inference_mode()
def materialize(source, calibrated, samples):
    scene = source.scene
    for rgb, depth_cm, labels in samples:
        images = torch.from_numpy(rgb).unsqueeze(0)
        depth, probabilities = scene.surfaces(images)
        geometry = scene.depth.reconstruct(depth)
        context = scene.surface_semantics(images, depth, probabilities,
                                          ground=source.voxel_ground_projection, geometry=geometry)
        features = scene.foreground_inputs(images, depth, probabilities)
        proposal = scene._project_calibration(calibrated, features, probabilities.movedim(2, -1), depth)[:, OBSTACLE]
        measured = torch.from_numpy(depth_cm.astype(np.float32)).unsqueeze(0).div(100).clamp(.25, MAX_DEPTH_METERS)
        target = torch.from_numpy(labels).unsqueeze(0).long()
        truth = scene.project(measured, torch.where(target < len(CLASSES), target, OTHER))[:, OBSTACLE].gt(0)
        yield context[:, OBSTACLE], proposal, geometry, context[:, ROAD], truth


def collect(fusion, samples, rng):
    rows = []
    for original, proposed, geometry, road, truth in samples:
        active = (original > 0) | (proposed > 0)
        tolerance = F.max_pool3d(truth.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
        features = fusion.features(original, proposed, geometry, road)[active]
        target = tolerance[active]
        if target.any():
            rows.append((features[target], torch.ones(int(target.sum()))))
        false = (~target).nonzero().flatten()
        if len(false):
            picks = torch.randperm(len(false), generator=rng)[:500]
            rows.append((features[false[picks]], torch.zeros(len(picks))))
    if not rows:
        raise ValueError("The synchronized captures contain no projected obstacle evidence.")
    return tuple(torch.cat(columns).clone() for columns in zip(*rows, strict=True))


@torch.inference_mode()
def evaluate(samples, corridor, threshold=36, fusion=None):
    count = dict(reference=0, near_reference=0, false_voxels=0, false_confidence=0.)
    for original, candidate, geometry, road, truth in samples:
        evidence = original if fusion is None else fusion(original, candidate, geometry, road)
        confirmed = corridor(truth)
        prediction = corridor(evidence) >= threshold
        neighbor = F.max_pool3d(evidence.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1) >= threshold
        count["reference"] += int(confirmed.sum())
        count["near_reference"] += int((confirmed & corridor(neighbor)).sum())
        count["false_voxels"] += int((prediction & ~confirmed).sum())
        count["false_confidence"] += float(corridor(evidence)[~confirmed].float().sum() / 255)
    count["recall"] = count["near_reference"] / count["reference"] if count["reference"] else None
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "checkpoint", "train-recordings", "validation-recordings", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--training-capture", action="append", required=True, type=Path)
    parser.add_argument("--holdout-ticks", type=int, nargs="+", default=[])
    parser.add_argument("--steps", type=int, default=520)
    args = parser.parse_args()
    if args.steps < 40:
        parser.error("Run at least 40 training steps.")
    torch.set_num_threads(1)
    torch.manual_seed(60419)
    rng = torch.Generator().manual_seed(60427)
    source = SemanticDriver(args.baseline, "cpu")
    calibrated = SemanticDriver(args.checkpoint, "cpu")
    if source.scene.obstacles is not None or calibrated.scene.obstacles is None:
        parser.error("Use a baseline checkpoint and its independently calibrated obstacle checkpoint.")
    if any(not torch.equal(value, calibrated.scene.state_dict()[name])
           for name, value in source.scene.state_dict().items()):
        parser.error("The baseline and calibration must share their original perception weights.")
    script = Path(__file__).with_name("train-foreground-surfaces.py")
    recorded = runpy.run_path(str(script))["recorded_samples"]
    corridor = runpy.run_path(str(Path(__file__).with_name("diagnose-foreground.py")))["corridor"]
    fusion = ObstacleVoxelFusion(GRID_SHAPE, GRID_ORIGIN, VOXEL_EDGE)
    hold = set(args.holdout_ticks)
    # Split native frames before collecting model features.
    training = native_examples(args.training_capture, hold, held=False)
    validation = native_examples(args.training_capture, hold, held=True)
    features, target = collect(fusion, materialize(source, calibrated.scene.obstacles,
                                [*training, *recorded(args.train_recordings, 9)]), rng)
    positive = target.nonzero().flatten()
    negative = (target == 0).nonzero().flatten()
    if not len(positive) or not len(negative):
        parser.error("The training capture must contain genuine and mistaken obstacle evidence.")
    archived = list(materialize(source, calibrated.scene.obstacles, recorded(args.validation_recordings, 9)))
    native = list(materialize(source, calibrated.scene.obstacles, validation))
    baseline = {"archived": evaluate(archived, corridor), "native": evaluate(native, corridor)}
    history = {"baseline": baseline, "samples": {"positive": len(positive), "negative": len(negative)},
               "native_holdout_ticks": args.holdout_ticks, "rounds": []}
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=.003, weight_decay=.006)
    args.output.mkdir(exist_ok=False, parents=True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    best = float("inf")
    for step in range(1, args.steps + 1):
        ids = torch.cat((positive[torch.randint(len(positive), (640,), generator=rng)],
                         negative[torch.randint(len(negative), (1280,), generator=rng)]))
        logits = fusion.network(features[ids]).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, target[ids]) + .015 * logits.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step not in (80, 200, 360, args.steps):
            continue
        with torch.no_grad():
            for bias in (-1.2, -.3, .6, 1.5, 2.4):
                for retention in (.75, 1.):
                    fusion.bias_offset.fill_(bias)
                    fusion.retention.fill_(retention)
                    measures = {"archived": evaluate(archived, corridor, fusion=fusion),
                                "native": evaluate(native, corridor, fusion=fusion)}
                    archived_recall = measures["archived"]["recall"]
                    preserved = baseline["archived"]["recall"] is None or (
                        archived_recall >= baseline["archived"]["recall"] - .05)
                    score = measures["native"]["false_confidence"] + .22 * measures["archived"]["false_confidence"]
                    row = dict(step=step, bias=bias, retention=retention, preserved=preserved, score=score, **measures)
                    history["rounds"].append(row)
                    if preserved and score < best:
                        best = score
                        history["selected"] = row
                        payload["obstacle_voxel_fusion"] = OBSTACLE_VOXEL_FUSION
                        payload["scene"].update({f"obstacle_fusion.{name}": value
                                                 for name, value in fusion.state_dict().items()})
                        pending = args.output / "candidate.pending.pt"
                        torch.save(payload, pending)
                        pending.replace(args.output / "candidate.pt")
        write_json(args.output / "training.json", history)
        print(step, loss.item(), history.get("selected"), flush=True)


def native_examples(paths, excluded, *, held):
    for folder in paths:
        poses = json.loads((folder / "capture.json").read_text())["poses"]
        with np.load(folder / "supervision.npz", allow_pickle=False) as data:
            values = (data[key] for key in ("rgb", "depth_cm", "semantic"))
            for pose, record in zip(poses, zip(*values, strict=True), strict=True):
                if (pose.get("replay_tick") in excluded) == held:
                    yield record


if __name__ == "__main__":
    main()
