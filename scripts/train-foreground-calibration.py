"""Calibrate camera vehicle and obstacle logits on synchronized CARLA labels."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, VEHICLE
from avlab.semantic_world import SemanticDriver


FOREGROUND = torch.tensor((VEHICLE, OBSTACLE))


def episode_samples(root):
    for folder in sorted(root.glob("seed-*")):
        rgb = np.load(folder / "camera.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(folder / "semantic.npy", mmap_mode="r", allow_pickle=False)
        indices = np.linspace(0, len(rgb) - 1, min(12, len(rgb))).round().astype(int)
        for index in indices:
            yield rgb[index].copy(), labels[index].copy()


def random_part(mask, limit, generator):
    indices = mask.nonzero().flatten()
    if len(indices) > limit:
        indices = indices[torch.randperm(len(indices), generator=generator)[:limit]]
    return indices


@torch.no_grad()
def collect(scene, samples, generator):
    features, reference, logits = [], [], []
    for rgb, labels in samples:
        image = torch.from_numpy(rgb).unsqueeze(0)
        depth = scene.depth.log_depth(image).exp()
        hidden = scene.classification_features(image, depth)
        scores = scene.classifier[-1](hidden).movedim(1, -1).flatten(0, 2)
        hidden = hidden.movedim(1, -1).flatten(0, 2)
        truth = torch.from_numpy(labels).flatten().long()
        valid = truth < len(CLASSES)
        positive = torch.isin(truth, FOREGROUND)
        hard_negative = valid & ~positive & torch.isin(scores.argmax(-1), FOREGROUND)
        other = valid & ~positive & ~hard_negative
        selected = torch.cat((random_part(positive & (truth == VEHICLE), 1024, generator),
                              random_part(positive & (truth == OBSTACLE), 1024, generator),
                              random_part(hard_negative, 1536, generator),
                              random_part(other, 1024, generator)))
        features.append(hidden[selected])
        reference.append(truth[selected])
        logits.append(scores[selected])
    return tuple(torch.cat(values) for values in (features, reference, logits))


@torch.no_grad()
def class_counts(driver, samples):
    hits = torch.zeros((len(FOREGROUND), 3), dtype=torch.long)
    for rgb, labels in samples:
        _, scores = driver.scene.surfaces(torch.from_numpy(rgb).unsqueeze(0))
        predicted = scores.argmax(2).squeeze(0)
        reference = torch.from_numpy(labels)
        valid = reference < len(CLASSES)
        for i, label in enumerate(FOREGROUND):
            selected = (predicted == label) & valid
            present = reference == label
            hits[i] += torch.tensor(((selected & present).sum(), present.sum(), selected.sum()))
    return {CLASSES[label]: {"true_positive": true, "reference": present, "predicted": inferred,
                            "recall": true / present if present else None}
            for label, (true, present, inferred) in zip(FOREGROUND, hits.tolist(), strict=True)}


def evaluate(driver, native, rows, ordinary, diagnose):
    foreground = {"vehicle": 0, "obstacle": 0}
    native_pixels = {label: {"predicted": 0, "reference": 0, "true_positive": 0} for label in foreground}
    for index in rows:
        result = diagnose(driver, native["rgb"][index], native["depth_cm"][index], native["semantic"][index])
        for name in foreground:
            foreground[name] += result[name]["predicted"]["unconfirmed"]
            for key, count in result[name]["image_pixels"].items():
                native_pixels[name][key] += count
    return {"unconfirmed_native_corridor_voxels": foreground, "native_pixels": native_pixels,
            "recorded_class_counts": class_counts(driver, ordinary)}


def acceptable(candidate, baseline):
    for label, metrics in baseline["recorded_class_counts"].items():
        if metrics["recall"] is not None:
            recall = candidate["recorded_class_counts"][label]["recall"]
            if recall < max(0, metrics["recall"] - .10):
                return False
    return True


def fit(driver, args, native, train_rows, validation_rows, diagnose):
    rng = torch.Generator().manual_seed(41811)
    native_bank = collect(driver.scene, ((native["rgb"][i], native["semantic"][i]) for i in train_rows), rng)
    prior_bank = collect(driver.scene, episode_samples(args.train_recordings), rng)
    ordinary = list(episode_samples(args.validation_recordings))
    if not ordinary:
        raise ValueError("Validation needs at least one recorded route.")
    baseline = evaluate(driver, native, validation_rows, ordinary, diagnose)
    head = driver.scene.classifier[-1]
    base_weight = head.weight.detach().clone()
    base_bias = head.bias.detach().clone()
    weight = torch.nn.Parameter(torch.zeros_like(base_weight[FOREGROUND, :, 0, 0]))
    bias = torch.nn.Parameter(torch.zeros_like(base_bias[FOREGROUND]))
    optimizer = torch.optim.AdamW((weight, bias), lr=.002)
    coefficients = torch.tensor([1., 1., 1., 1., 2.4, 1., 2.0])
    stats = {"baseline": baseline, "epochs": [], "class_rows": [CLASSES[label] for label in FOREGROUND]}
    best = None
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    for epoch in range(1, args.epochs + 1):
        for _ in range(48):
            indices = [torch.randint(len(bank[0]), (1536,), generator=rng) for bank in (native_bank, prior_bank)]
            hidden, truth, logits = (torch.cat([bank[i][j] for bank, j in zip((native_bank, prior_bank), indices)])
                                     for i in range(3))
            delta = F.linear(hidden, weight, bias)
            corrected = logits.clone()
            corrected[:, FOREGROUND] += delta
            loss = F.cross_entropy(corrected, truth, weight=coefficients)
            loss += .008 * delta[1536:].square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 4 and epoch != args.epochs:
            continue
        with torch.no_grad():
            head.weight[FOREGROUND] = base_weight[FOREGROUND] + weight[:, :, None, None]
            head.bias[FOREGROUND] = base_bias[FOREGROUND] + bias
        metrics = evaluate(driver, native, validation_rows, ordinary, diagnose)
        preserved = acceptable(metrics, baseline)
        metrics.update(epoch=epoch, preserved_reference_recall=preserved)
        stats["epochs"].append(metrics)
        errors = sum(metrics["unconfirmed_native_corridor_voxels"].values())
        baseline_errors = sum(baseline["unconfirmed_native_corridor_voxels"].values())
        if preserved and errors < baseline_errors and (best is None or errors < best):
            best = errors
            stats["selected_epoch"] = epoch
            payload["scene"] = driver.scene.state_dict()
            pending = args.output / "candidate.pending.pt"
            torch.save(payload, pending)
            pending.replace(args.output / "candidate.pt")
        write_json(args.output / "training.json", stats)
        print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "capture", "train-recordings", "validation-recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--validation-ticks", type=int, nargs="+", required=True)
    parser.add_argument("--validation-progress", type=float, nargs="+", default=[])
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    poses = json.loads((args.capture / "capture.json").read_text())["poses"]
    validation = [i for i, row in enumerate(poses) if row.get("replay_tick") in args.validation_ticks
                  or row.get("reference_progress_m") in args.validation_progress]
    training = [i for i in range(len(poses)) if i not in validation]
    if not training or not validation:
        parser.error("The native capture needs disjoint training and validation poses.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    driver = SemanticDriver(args.checkpoint, "cpu")
    diagnose = runpy.run_path(str(Path(__file__).with_name("diagnose-foreground.py")))["diagnose"]
    with np.load(args.capture / "supervision.npz", allow_pickle=False) as archive:
        native = {key: archive[key] for key in ("rgb", "depth_cm", "semantic")}
    fit(driver, args, native, training, validation, diagnose)


if __name__ == "__main__":
    main()
