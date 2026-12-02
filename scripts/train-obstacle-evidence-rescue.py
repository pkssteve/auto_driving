"""Train a positive obstacle evidence correction while preserving the current 3D reconstruction."""

import argparse
from pathlib import Path
import runpy
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER, ROAD
from avlab.semantic_world import SemanticDriver


class Observation(NamedTuple):
    base: torch.Tensor
    proposal: torch.Tensor
    features: torch.Tensor
    eligible: torch.Tensor
    truth: torch.Tensor


@torch.no_grad()
def materialize(base, alternative, recordings):
    source = base.scene
    batches = []
    for rgb, depth_cm, label in recordings:
        image = torch.as_tensor(rgb).unsqueeze(0)
        depth, confidence = source.surfaces(image)
        geometry = source.depth.reconstruct(depth)
        parent = source.surface_semantics(image, depth, confidence, ground=base.voxel_ground_projection,
                                          geometry=geometry)
        other = alternative.scene.surface_semantics(image, depth, confidence,
                                                     ground=alternative.voxel_ground_projection,
                                                     geometry=geometry)
        original, proposal = parent[:, OBSTACLE], other[:, OBSTACLE]
        eligible = proposal > original
        local = source.obstacle_fusion.features(original, proposal, geometry, parent[:, ROAD])
        measured = torch.from_numpy(depth_cm.astype(np.float32)).div(100).unsqueeze(0).clamp(.25, MAX_DEPTH_METERS)
        labels = torch.from_numpy(label).long().unsqueeze(0)
        truth = source.project(measured, torch.where(labels < len(CLASSES), labels, OTHER))[:, OBSTACLE] > 0
        batches.append(Observation(original, proposal, local[eligible], eligible, truth))
    return batches


@torch.inference_mode()
def evaluate(frames, corridor, network=None, offset=0.):
    totals = dict(reference=0, recovered=0, unsupported=0, added=0)
    for frame in frames:
        estimate = frame.base.clone()
        if network is not None:
            gate = (network(frame.features).flatten() + offset).sigmoid()
            added = (frame.proposal[frame.eligible].float() * gate).round().to(torch.uint8)
            estimate[frame.eligible] = torch.maximum(estimate[frame.eligible], added)
        truth = corridor(frame.truth)
        raw = corridor(estimate >= 36)
        incumbent = corridor(frame.base >= 36)
        observed = F.max_pool3d(raw.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
        matches = F.max_pool3d(truth.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
        totals["reference"] += int(truth.sum())
        totals["recovered"] += int((observed & truth).sum())
        totals["unsupported"] += int((~matches & raw).sum())
        totals["added"] += int((~incumbent & raw).sum())
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "proposal", "held-native", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("training", "validation"):
        for kind in ("recordings", "native"):
            parser.add_argument(f"--{name}-{kind}", type=Path, action="append", default=[])
    parser.add_argument("--steps", default=240, type=int)
    args = parser.parse_args()
    sources = (*args.training_recordings, *args.validation_recordings, *args.training_native,
               *args.validation_native, args.held_native)
    if args.steps < 60 or len({path.resolve() for path in sources}) != len(sources):
        parser.error("Choose at least 60 steps and distinct training, validation, and held recordings.")
    torch.set_num_threads(1)
    torch.manual_seed(19471)
    rng = torch.Generator().manual_seed(19473)
    paths = Path(__file__).parent
    training = runpy.run_path(str(paths / "train-foreground-surfaces.py"))
    measurement = runpy.run_path(str(paths / "diagnose-foreground.py"))
    corridor = measurement["corridor"]
    base = SemanticDriver(args.checkpoint, "cpu")
    candidate = SemanticDriver(args.proposal, "cpu")
    if base.scene.obstacle_fusion is None:
        parser.error("Use the established obstacle reconstruction checkpoint.")
    first, second = base.scene.state_dict(), candidate.scene.state_dict()
    if first.keys() != second.keys() or any(not torch.equal(value, second[name]) for name, value in first.items()
                                            if not name.startswith("obstacles.layers.4.")):
        parser.error("The proposal must refine only the existing obstacle calibration readout.")

    def load(recordings, captures):
        records = [record for path in recordings for record in training["recorded_samples"](path, 14)]
        records.extend(record for path in captures for record in training["native_capture"](path)[1])
        return materialize(base, candidate, records)

    train = load(args.training_recordings, args.training_native)
    valid = load(args.validation_recordings, args.validation_native)
    if not train or not valid:
        parser.error("Provide training and validation 3D surroundings.")
    fields, labels = [], []
    x, y, z = measurement["axes"]("cpu")
    inside = (((z >= -.5) & (z < 2.25))[None, :, None, None]
              & ((x >= 2.25) & (x < 18.))[None, None, :, None] & (y.abs() <= 1.5)[None, None, None, :])
    for frame in train:
        mask = inside & (frame.proposal >= 20)
        near_truth = F.max_pool3d(frame.truth.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
        fields.append(frame.features[mask[frame.eligible]])
        labels.append(near_truth[frame.eligible & mask])
    features, truth = torch.cat(fields), torch.cat(labels)
    positive, negative = truth.nonzero().flatten(), (~truth).nonzero().flatten()
    if not len(positive) or not len(negative):
        parser.error("Need independently labelled supported and unsupported proposals.")
    model = nn.Sequential(nn.Linear(features.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.002)
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = evaluate(valid, corridor)
    report = {"validation_before": baseline, "rounds": [], "supported_training_voxels": len(positive),
              "unsupported_training_voxels": len(negative), "train_exposures": len(train),
              "validation_exposures": len(valid)}
    best = None
    for step in range(1, args.steps + 1):
        has_support = positive[torch.randint(len(positive), (96,), generator=rng)]
        unsupported = negative[torch.randint(len(negative), (288,), generator=rng)]
        indices = torch.cat((has_support, unsupported))
        logits = model(features[indices]).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, truth[indices].float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step not in (args.steps // 2, args.steps):
            continue
        for offset in (-2., -1.4, -.8, -.2, .4):
            measured = evaluate(valid, corridor, model, offset)
            eligible = measured["recovered"] > baseline["recovered"] and measured["unsupported"] <= baseline["unsupported"] + 4
            row = {"step": step, "offset": offset, "measured": measured, "eligible": eligible}
            report["rounds"].append(row)
            rank = (measured["recovered"], -measured["unsupported"])
            if eligible and (best is None or rank > best[0]):
                best = rank, step, offset, {name: value.detach().clone() for name, value in model.state_dict().items()}
            print(row, flush=True)
        write_json(args.output / "training.json", report)
    held = load([], [args.held_native])
    report["held_before"] = evaluate(held, corridor)
    if best is not None:
        _, step, offset, state = best
        model.load_state_dict(state)
        report["selected"] = {"step": step, "offset": offset}
        report["held_after"] = evaluate(held, corridor, model, offset)
        torch.save({"architecture": "positive-obstacle-evidence-v1", "weights": state, "offset": offset}, args.output / "rescue.pt")
    else:
        report.update(selected=None, held_after=report["held_before"])
    write_json(args.output / "training.json", report)


if __name__ == "__main__":
    main()
