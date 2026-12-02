"""Train 3D lane perception to weigh marking evidence on a per-scene basis."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver


class MarkingConfidence(nn.Module):
    """Combine the same frozen lane encoder's outputs under four marking views."""

    def __init__(self, feature_count):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(feature_count, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.mix[-1].weight)
        with torch.no_grad():
            self.mix[-1].bias.copy_(torch.tensor([3.0, 0.0, 0.0, 0.0]))

    def forward(self, features, predictions):
        confidence = self.mix(features).softmax(dim=1)
        return (predictions * confidence.unsqueeze(2)).sum(dim=1), confidence


@torch.no_grad()
def materialize(encoder, fields, labels):
    features, prediction = [], []
    for sample in fields.split(32):
        variants = [sample.clone() for _ in range(4)]
        variants[1][:, 1] = 0
        variants[2][:, 2] = 0
        variants[3][:, 1:] = 0
        views = torch.stack(variants, dim=1)
        hidden = encoder.layers[:-1](views.flatten(0, 1)).unflatten(0, views.shape[:2])
        pose = encoder.layers[-1](hidden)
        density = views.mean(dim=(-1, -2)).flatten(1)
        features.append(torch.cat((hidden.flatten(1), density), dim=1))
        prediction.append(pose)
    return torch.cat(features), torch.cat(prediction), labels


@torch.inference_mode()
def evaluate(groups, scale, gate=None):
    result = {}
    for name, (features, candidate, labels) in groups.items():
        if gate is None:
            poses = candidate[:, 0]
            confidence = [1., 0., 0., 0.]
        else:
            poses, weights = gate(features, candidate)
            confidence = weights.mean(0).tolist()
        errors = (poses - labels) / scale
        result[name] = {"count": len(labels), "mae": errors.abs().mean(0).tolist(),
                        "average_confidence": confidence}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "archive", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("train", "validation", "test"):
        parser.add_argument(f"--{name}-drive", required=True, type=Path, action="append")
    parser.add_argument("--steps", default=280, type=int)
    parser.add_argument("--reference-weight", type=float, default=0.,
                        help="Use measured lane-pose errors to supervise the relative view confidence during training.")
    args = parser.parse_args()
    drives = (*args.train_drive, *args.validation_drive, *args.test_drive)
    if args.steps < 60 or len({path.resolve() for path in drives}) != len(drives):
        parser.error("Choose at least 60 steps and distinct recorded drives across splits.")
    if not np.isfinite(args.reference_weight) or args.reference_weight < 0.:
        parser.error("Use a finite nonnegative reference weight.")
    torch.set_num_threads(1)
    paths = Path(__file__).parent
    lane = runpy.run_path(str(paths / "adapt-voxel-lane.py"))
    annotation = runpy.run_path(str(paths / "collect-voxel-lane-data.py"))
    scale = runpy.run_path(str(paths / "train-voxel-lane.py"))["SCALE"]
    driver = SemanticDriver(args.checkpoint, "cpu", load_perception=False)
    encoder = driver.policy.voxel_lane
    if encoder is None:
        parser.error("Provide a learned voxel lane encoder.")
    train, archive_validation = lane["read_archive"](args.archive, [37511, 41025], driver.voxel_ground_projection)

    def observed(drive):
        return lane["recorded_drive"](drive, annotation)

    def prepare(fields, labels, *, no_markings=False):
        if no_markings:
            fields = lane["without_paint"](fields, centerline=True)
        return materialize(encoder, fields, labels)

    recordings = [prepare(*observed(path)) for path in args.train_drive]
    cached_archive = prepare(*train)
    bank = tuple(torch.cat(values) for values in zip(*recordings, strict=True))
    validation = {"archive": prepare(*archive_validation)}
    validation.update({str(path): prepare(*observed(path)) for path in args.validation_drive})
    test = {}
    for path in args.test_drive:
        record = observed(path)
        test[str(path)] = prepare(*record)
        test[f"{path}/surface_only"] = prepare(*record, no_markings=True)
    original = evaluate(validation, scale)
    source = evaluate(test, scale)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"validation_before": original, "test_before": source, "rounds": [],
              "validation_paths": [str(path) for path in args.validation_drive],
              "train_paths": [str(path) for path in args.train_drive], "reference_weight": args.reference_weight}
    def baseline_loss(metrics):
        weights = np.asarray([1., 4., 4.])
        return float(np.mean([np.asarray(row["mae"]) @ weights for row in metrics.values()]))

    best_value = baseline_loss(original)
    best = None
    for variant, retain in (("adaptive", .16), ("protected", .65)):
        torch.manual_seed(71740)
        gate = MarkingConfidence(bank[0].shape[1])
        optimizer = torch.optim.AdamW(gate.parameters(), lr=.0012, weight_decay=.002)
        rng = torch.Generator().manual_seed(71745)
        for step in range(1, args.steps + 1):
            local_ids = torch.randint(len(bank[0]), (72,), generator=rng)
            archive_ids = torch.randint(len(cached_archive[0]), (72,), generator=rng)
            local_features, local_poses, local_labels = (item[local_ids] for item in bank)
            archive_features, archive_poses, archive_labels = (item[archive_ids] for item in cached_archive)
            observed_pose, local_confidence = gate(local_features, local_poses)
            protected_pose, archive_confidence = gate(archive_features, archive_poses)
            objective = F.smooth_l1_loss(observed_pose, local_labels, beta=.15)
            objective += .7 * F.smooth_l1_loss(protected_pose, archive_labels, beta=.15)
            objective += retain * F.smooth_l1_loss(protected_pose, archive_poses[:, 0], beta=.15)
            if args.reference_weight:
                views = torch.cat((local_poses, archive_poses))
                goal = torch.cat((local_labels, archive_labels)).unsqueeze(1)
                error = (((views - goal) / scale).abs() * views.new_tensor([1., 4., 4.])).sum(2)
                target = (-error / .14).softmax(dim=1)
                confidence = torch.cat((local_confidence, archive_confidence))
                objective += args.reference_weight * -(target * confidence.clamp_min(1e-7).log()).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            if step not in (args.steps // 2, args.steps):
                continue
            stats = evaluate(validation, scale, gate)
            eligible = all(all(after <= before + limit for after, before, limit in
                               zip(row["mae"], original[name]["mae"], (.03, .015, .015), strict=True))
                           for name, row in stats.items())
            loss = baseline_loss(stats)
            report["rounds"].append({"variant": variant, "step": step, "score": loss,
                                     "eligible": eligible, "validation": stats})
            if eligible and loss < best_value:
                best_value = loss
                best = variant, step, {key: value.detach().clone() for key, value in gate.state_dict().items()}
            print(variant, step, eligible, loss, flush=True)
            write_json(args.output / "training.json", report)
    if best is None:
        report.update(selected=None, test_after=source)
    else:
        variant, step, params = best
        gate.load_state_dict(params)
        report.update(selected={"variant": variant, "step": step}, test_after=evaluate(test, scale, gate))
        torch.save({"architecture": "lane-marking-confidence-prototype-v1", "weights": params,
                    "parent_checkpoint": str(args.checkpoint)}, args.output / "gate.pt")
    write_json(args.output / "training.json", report)


if __name__ == "__main__":
    main()
