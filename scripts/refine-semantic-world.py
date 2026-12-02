"""Train a depth residual and refit the direct pedal policy on the updated voxels."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from avlab.metrics import write_json
from avlab.semantic_labels import CENTERLINE, CLASSES, OBSTACLE, PEDESTRIAN, ROAD, VEHICLE
from avlab.semantic_world import (
    CORRIDOR_CONTEXT, DEPTH_REFINEMENT, PEDAL_DECODING, SemanticDriver, SemanticPedalPolicy, SemanticWorld, decode_pedals,
    _volume_datasets, semantic_metadata,
)
from avlab.surround import _episode_directories, _save_checkpoint
from avlab.vision import ImitationDataset


class DepthSamples(Dataset):
    def __init__(self, scenes, model, batch):
        self.scenes = scenes
        depth, semantics = [], []
        with torch.no_grad():
            for rgb, *_ in DataLoader(scenes, batch_size=batch):
                log_depth = model.depth.log_depth(rgb)
                depth.append(log_depth.half())
                semantics.append(model.classify(rgb, log_depth.exp()).softmax(2).half())
        self.depth = torch.cat(depth)
        self.semantics = torch.cat(semantics)

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        images, depth_cm, classes, _, _ = self.scenes[index]
        return images, depth_cm, classes, self.depth[index], self.semantics[index]


def masks(depth, labels):
    known = labels != 255
    near = known & (depth >= 0.25) & (depth <= 25)
    return {"scene": known & (depth >= 0.25) & (depth < 50),
            "near_road": near & (labels >= ROAD) & (labels <= CENTERLINE),
            **{CLASSES[category]: near & (labels == category) for category in (VEHICLE, PEDESTRIAN, OBSTACLE)}}


def depth_epoch(scene, loader, optimizer=None, *, use_residual, voxels=False):
    total = Counter()
    absolute, relative, pixels = Counter(), Counter(), Counter()
    class_union = torch.zeros(len(CLASSES), dtype=torch.int64)
    overlap = torch.zeros_like(class_union)
    scene.eval()
    for rgb, reference, labels, base_log, probabilities in loader:
        reference = reference.float() / 100
        base_log, probabilities = base_log.float(), probabilities.float()
        with torch.set_grad_enabled(optimizer is not None):
            if optimizer is not None:
                eligible = (labels != 255).flatten(2).any(2)
                actor = ((labels >= VEHICLE) & (labels <= OBSTACLE)).flatten(2).any(2)
                views = eligible & (actor | (torch.rand(eligible.shape) < 0.45))
                if not views.any():
                    views = eligible
                prediction = scene.depth_residual(rgb, base_log, probabilities, scene.depth.rays, views)
                groups = masks(reference[views], labels[views])
                target = reference[views].clamp_min(0.25).log()
                error = F.smooth_l1_loss(prediction, target, reduction="none", beta=0.20)
                losses = [error[mask].mean() * (0.7 if key == "scene" else 1.0)
                          for key, mask in groups.items() if mask.any()]
                loss = torch.stack(losses).mean() + 0.02 * (prediction - base_log[views]).abs().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total["loss"] += loss.item() * len(rgb)
                total["frames"] += len(rgb)
                continue
            elif use_residual:
                prediction = scene.depth_residual(rgb, base_log, probabilities, scene.depth.rays).exp()
            else:
                prediction = base_log.exp()
            delta = (prediction - reference).abs()
            for key, mask in masks(reference, labels).items():
                absolute[key] += delta[mask].sum().item()
                relative[key] += (delta[mask] / reference[mask]).sum().item()
                pixels[key] += int(mask.sum())
            if voxels:
                reference_grid = scene.project(reference.masked_fill(labels == 255, 60), labels.masked_fill(labels == 255, 0)) > 0
                predicted_grid = scene.project(prediction.masked_fill(labels == 255, 60), probabilities.argmax(2)) > 0
                overlap += (reference_grid & predicted_grid).sum((0, 2, 3, 4))
                class_union += (reference_grid | predicted_grid).sum((0, 2, 3, 4))
    if optimizer is not None:
        return {"frames": total["frames"], "loss": total["loss"] / total["frames"]}
    rows = {key: {"pixels": count, "mae_m": absolute[key] / count, "absolute_relative_error": relative[key] / count}
            for key, count in pixels.items() if count}
    if voxels:
        rows["voxel_iou"] = {key: float(intersection / union) if union else None
                             for key, intersection, union in zip(CLASSES, overlap, class_union)}
    return rows


def policy_loss(policy, batch, *, urgent=False):
    geometry, semantic, speed, target = batch
    output = policy(geometry, semantic, speed)
    signed = output[:, 1] - output[:, 2]
    required = target[:, 1] - target[:, 2]
    required += 0.05 * required.sign()
    steer = F.smooth_l1_loss(output[:, 0], target[:, 0], beta=0.04)
    pedals = F.smooth_l1_loss(signed, required, beta=0.12)
    if urgent:
        return 4 * steer + pedals
    spurious_braking = (target[:, 2] == 0) * (-signed - 0.035).relu().square()
    return 8 * steer + pedals + 3 * spurious_braking.mean()


@torch.no_grad()
def policy_report(policy, loader, *, signed):
    counts = Counter()
    errors = torch.zeros(3)
    for geometry, semantic, speed, target in loader:
        action = decode_pedals(policy(geometry, semantic, speed), signed=signed)
        brake = action[:, 2] > 0.05
        expected = target[:, 2] > 0.05
        errors += (action - target).abs().sum(dim=0)
        counts.update({"frames": len(action), "brake_requests": int(brake.sum()), "brake_targets": int(expected.sum()),
                       "correct_brake_requests": int((brake & expected).sum()),
                       "false_brake_requests": int((brake & ~expected).sum()),
                       "simultaneous_requests": int(((action[:, 1] > 0) & (action[:, 2] > 0)).sum()),
                       "strong_brake_requests": int((action[:, 2] > 0.5).sum())})
    return {**counts, "action_mae": (errors / counts["frames"]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    for name in ("baseline", "routine", "train", "validation", "labels-train", "labels-validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=name not in ("labels-train", "labels-validation"))
    parser.add_argument("--depth-epochs", default=10, type=int)
    parser.add_argument("--policy-epochs", default=32, type=int)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--refinement-from", type=Path)
    parser.add_argument("--corridor-context", action="store_true")
    args = parser.parse_args()
    if min(args.depth_epochs, args.policy_epochs, args.threads) < 1:
        parser.error("Epoch and thread counts must be positive.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(37100)
    originals = (_episode_directories(args.train), _episode_directories(args.validation))
    extra = tuple(_episode_directories(path) if path else [] for path in (args.labels_train, args.labels_validation))
    train_paths, val_paths = (a + b for a, b in zip(originals, extra))
    if {path.name for path in train_paths} & {path.name for path in val_paths}:
        raise ValueError("Training and validation scenes must be disjoint.")
    fields = ("camera", "depth_cm", "semantic", "nav", "action")
    initial = SemanticDriver(args.baseline, "cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"depth": [], "policy": [], "train_seeds": [p.name for p in train_paths],
              "validation_seeds": [p.name for p in val_paths]}
    if args.refinement_from:
        scene = SemanticDriver(args.refinement_from, "cpu").scene
        if scene.depth_residual is None:
            raise ValueError("The supplied checkpoint has no depth refinement.")
        report["depth_source"] = str(args.refinement_from)
    else:
        scene = fit_depth(args, initial, train_paths, val_paths, fields, report)
    write_json(args.output / "report.json", report)

    samples = [DataLoader(ImitationDataset(paths, fields), batch_size=8) for paths in originals]
    train, urgent = _volume_datasets(scene, samples[0], torch.device("cpu"))
    validation, urgent_val = _volume_datasets(scene, samples[1], torch.device("cpu"))
    if urgent is None or urgent_val is None:
        raise ValueError("No approach examples with visible obstacles or road users.")
    previous_validation, previous_urgent = _volume_datasets(initial.scene, samples[1], torch.device("cpu"))
    report["baseline_control"] = {
        "routine": policy_report(initial.policy, DataLoader(previous_validation, batch_size=24), signed=False),
        "urgent": policy_report(initial.policy, DataLoader(previous_urgent, batch_size=24), signed=False),
    }
    policy = SemanticDriver(args.routine, "cpu").policy
    if args.corridor_context:
        policy = add_corridor_context(policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.00045)
    routine_loader = DataLoader(train, batch_size=24, shuffle=True)
    normal_eval = DataLoader(validation, batch_size=24)
    urgent_eval = DataLoader(urgent_val, batch_size=24)
    best = float("inf")
    for epoch in range(1, args.policy_epochs + 1):
        policy.train()
        for normal in routine_loader:
            selected = torch.randint(len(urgent), (10,))
            urgent_batch = tuple(tensor[selected] for tensor in urgent.tensors)
            urgent_weight = 0.72 if args.corridor_context else 0.22
            loss = policy_loss(policy, normal) + urgent_weight * policy_loss(policy, urgent_batch, urgent=True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        policy.eval()
        ordinary = policy_report(policy, normal_eval, signed=True)
        hazard = policy_report(policy, urgent_eval, signed=True)
        row = {"epoch": epoch, "routine": ordinary, "urgent": hazard}
        report["policy"].append(row)
        brake_weight = 0.6 if args.corridor_context else 0.2
        score = (ordinary["action_mae"][0] * 3 + ordinary["action_mae"][1]
                 + 2 * ordinary["false_brake_requests"] / ordinary["frames"] + brake_weight * hazard["action_mae"][2])
        if score < best:
            best = score
            report["policy_epoch"] = epoch
            _save_checkpoint({"metadata": semantic_metadata(), "scene": scene.state_dict(), "policy": policy.state_dict(),
                              "depth_refinement": DEPTH_REFINEMENT, "pedal_decoding": PEDAL_DECODING,
                              "policy_context": CORRIDOR_CONTEXT if args.corridor_context else None},
                             args.output / "semantic-pedals.pt")
        write_json(args.output / "report.json", report)
        print("policy", row, flush=True)


def fit_depth(args, initial, train_paths, val_paths, fields, report):
    scene = SemanticWorld(refine_depth=True).eval()
    missing, unexpected = scene.load_state_dict(initial.scene.state_dict(), strict=False)
    if unexpected or set(missing) != {f"depth_residual.{key}" for key in scene.depth_residual.state_dict()}:
        raise ValueError("Expected the previous depth model without a residual.")
    scene.requires_grad_(False)
    scene.depth_residual.requires_grad_(True)
    depth_train, depth_val = (
        DepthSamples(ImitationDataset(paths, fields), scene, 8) for paths in (train_paths, val_paths)
    )
    train_loader = DataLoader(depth_train, batch_size=8, shuffle=True)
    val_loader = DataLoader(depth_val, batch_size=8)
    report["baseline_depth"] = depth_epoch(scene, val_loader, use_residual=False, voxels=True)
    optimizer = torch.optim.AdamW(scene.depth_residual.parameters(), lr=0.0011)
    best = float("inf")
    for epoch in range(1, args.depth_epochs + 1):
        trained = depth_epoch(scene, train_loader, optimizer, use_residual=True)
        validation = depth_epoch(scene, val_loader, use_residual=True)
        report["depth"].append({"epoch": epoch, "train": trained, "validation": validation})
        score = sum(validation[key]["absolute_relative_error"] for key in ("scene", "near_road", "vehicle", "pedestrian", "obstacle"))
        if score < best:
            best = score
            report["depth_epoch"] = epoch
            _save_checkpoint(scene.depth_residual.state_dict(), args.output / "depth.pt")
        write_json(args.output / "report.json", report)
        print("depth", epoch, round(score, 4), {k: round(v["mae_m"], 2) for k, v in validation.items()}, flush=True)
    scene.depth_residual.load_state_dict(torch.load(args.output / "depth.pt", weights_only=True))
    report["candidate_depth"] = depth_epoch(scene, val_loader, use_residual=True, voxels=True)
    return scene


@torch.no_grad()
def add_corridor_context(previous):
    policy = SemanticPedalPolicy(corridor_context=True)
    policy.encoder.load_state_dict(previous.encoder.state_dict())
    policy.head[2].load_state_dict(previous.head[2].state_dict())
    policy.head[0].weight.zero_()
    policy.head[0].weight[:, :previous.head[0].in_features].copy_(previous.head[0].weight)
    policy.head[0].bias.copy_(previous.head[0].bias)
    return policy


if __name__ == "__main__":
    main()
