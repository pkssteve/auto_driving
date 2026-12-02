"""Fit RGB pedestrian labels and distances using disjoint CARLA recordings."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import DEPTH_STRIDE, MODEL_Y_2025, policy_camera_names
from avlab.metrics import write_json
from avlab.semantic_labels import PEDESTRIAN
from avlab.semantic_world import PEDESTRIAN_CONFIDENCE, PEDESTRIAN_SURFACES, PedestrianSurfaces, SemanticDriver
from avlab.surround import _episode_directories, _save_checkpoint


def data_for_recordings(scene, paths):
    records = []
    for path in paths:
        rgb, reference, tags = (np.load(path / f"{name}.npy", mmap_mode="r")
                                for name in ("camera", "depth_cm", "semantic"))
        # Keep all foreground views. Sample routine backgrounds across each route and camera.
        mask = tags == PEDESTRIAN
        positive = mask.any((2, 3))
        frame, view = np.nonzero(positive | ((np.arange(len(rgb))[:, None] % 4) == 0))
        unique, positions = np.unique(frame, return_inverse=True)
        base = reference_depths(scene, rgb, unique)
        records.append((torch.from_numpy(rgb[frame, view]), base[positions, view],
                        torch.from_numpy(mask[frame, view]), torch.from_numpy(tags[frame, view] != 255),
                        torch.from_numpy(reference[frame, view].astype(np.float32)) / 100,
                        torch.from_numpy(mask[frame, view])))
    if not records:
        raise ValueError("No CARLA recordings found.")
    return tuple(torch.cat(column) for column in zip(*records, strict=True))


@torch.no_grad()
def reference_depths(scene, rgb, selection):
    return torch.cat([scene.base_surfaces(torch.from_numpy(rgb[rows].copy()))[0]
                      for rows in np.array_split(selection, (len(selection) + 7) // 8)])


@torch.no_grad()
def native_views(scene, folder, *, validation_seeds, validation):
    files = sorted(folder.glob("*.npz")) if folder else []
    view = policy_camera_names(MODEL_Y_2025).index("front_main")
    items = []
    for file in files:
        if (int(file.stem.split("-")[0]) in validation_seeds) != validation:
            continue
        with np.load(file, allow_pickle=False) as sample:
            rgb = torch.from_numpy(sample["rgb"].copy())
            images = rgb[None, None].expand(1, len(policy_camera_names(MODEL_Y_2025)), -1, -1, -1)
            log_depth = scene.base_surfaces(images)[0][0, view]
            native_mask = torch.from_numpy(sample["pedestrian_mask"])
            mask = native_mask[::DEPTH_STRIDE, ::DEPTH_STRIDE]
            # A label uses the entire RGB cell. Depth supervision uses its precise camera ray.
            covered = F.max_pool2d(native_mask.float()[None, None], DEPTH_STRIDE)[0, 0].bool()
            depth = torch.from_numpy(sample["reference_depth_cm"].astype(np.float32)) / 100
            items.append((rgb, log_depth, covered, torch.ones_like(covered), depth, mask))
    return tuple(torch.stack(column) for column in zip(*items, strict=True)) if items else None


def loss_for_batch(model, batch, *, distance_finetune=False):
    rgb, base, foreground, valid, depth, depth_mask = batch
    # Mirror RGB and its labels together along the horizontal axis.
    if torch.rand(()) < 0.5:
        rgb, base, foreground, valid, depth, depth_mask = (rgb.flip(2), base.flip(2), foreground.flip(2),
                                                            valid.flip(2), depth.flip(2), depth_mask.flip(2))
    gain = torch.rand(len(rgb), 1, 1, 1) * 0.45 + 0.775
    bias = torch.rand(len(rgb), 1, 1, 3) * 32 - 16
    rgb = (rgb.float() * gain + bias).clamp(0, 255)
    logit, prediction = model(rgb, base)
    background = valid & ~foreground
    negatives = F.softplus(logit).masked_fill(~background, 0).flatten(1).topk(64, dim=1).values
    loss = negatives.mean() + 0.2 * F.softplus(logit[background]).mean()
    if foreground.any():
        loss = loss + 1.5 * F.softplus(-logit[foreground]).mean()
    depth_mask &= (depth >= 0.25) & (depth < 35)
    if depth_mask.any():
        loss = loss + 1.5 * F.smooth_l1_loss(prediction[depth_mask], depth[depth_mask].log(), beta=0.25)
    distant = depth_mask & (depth >= 11.0) & (depth <= 18.0)
    if distance_finetune and distant.any():
        loss = loss + 0.7 * F.softplus(-logit[distant]).mean()
    return loss


@torch.no_grad()
def choices(model, batch):
    rgb, base, mask, valid, depth, depth_mask = batch
    predictions = [model(rgb[start:start + 24], base[start:start + 24]) for start in range(0, len(rgb), 24)]
    logits, predicted_depth = (torch.cat(items) for items in zip(*predictions, strict=True))
    depth_mask = depth_mask & (depth >= 0.25) & (depth < 35)
    distant = depth_mask & (depth >= 11.0) & (depth <= 18.0)
    predicted_mae = float((predicted_depth[depth_mask].exp() - depth[depth_mask]).abs().mean())
    base_mae = float((base[depth_mask].exp() - depth[depth_mask]).abs().mean())
    rows = []
    for offset in np.arange(-1.0, 7.01, 0.5):
        supported = (logits - offset).sigmoid() >= PEDESTRIAN_CONFIDENCE
        tp = int((supported & mask).sum())
        fp = int((supported & valid & ~mask).sum())
        positives = int(mask.sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, positives)
        score = 2 * precision * recall / max(precision + recall, 1e-6)
        rows.append({"offset": float(offset), "pixels": positives, "true_positive": tp,
                     "false_positive": fp, "precision": precision, "recall": recall, "f1": score,
                     "distant_pixels": int(distant.sum()), "distant_true_positive": int((supported & distant).sum()),
                     "depth_mae_m": predicted_mae, "base_depth_mae_m": base_mae})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "train", "validation", "output", "native"):
        parser.add_argument(f"--{name}", type=Path, required=name != "native")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--native-validation-seed", type=int, action="append")
    parser.add_argument("--distance-finetune", action="store_true", help="Refine the existing pedestrian weights.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(66024)
    paths = [_episode_directories(path) for path in (args.train, args.validation)]
    if {p.name for p in paths[0]} & {p.name for p in paths[1]}:
        raise ValueError("Training and validation routes overlap.")
    base = SemanticDriver(args.checkpoint, "cpu")
    train, validation = (data_for_recordings(base.scene, split) for split in paths)
    validation_seeds = args.native_validation_seed or [3304]
    native_train, native_validation = (native_views(base.scene, args.native, validation_seeds=validation_seeds,
                                                   validation=split) for split in (False, True))
    if native_train is not None:
        train = tuple(torch.cat((old, native)) for old, native in zip(train, native_train, strict=True))
    positive = torch.where(train[2].flatten(1).any(1))[0]
    negative = torch.where(~train[2].flatten(1).any(1))[0]
    previous = base.scene.pedestrians
    model = PedestrianSurfaces(refine_labels=args.distance_finetune and previous is not None
                               and previous.label_residual is not None)
    if args.distance_finetune:
        if base.scene.pedestrians is None or native_train is None or native_validation is None:
            parser.error("Distance fine-tuning requires pedestrian weights and native data for both splits.")
        model.load_state_dict(previous.state_dict())
        model.score_offset.zero_()
        native_start = len(train[0]) - len(native_train[0])
        exact = positive[positive >= native_start]
        positive = torch.cat((positive, exact, exact))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00065 if args.distance_finetune else 0.002)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not args.distance_finetune and payload.pop("pedestrian_label_residual", None):
        payload["scene"] = {name: weights for name, weights in payload["scene"].items()
                            if not name.startswith("pedestrians.label_residual.")}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"training_routes": [p.name for p in paths[0]], "validation_routes": [p.name for p in paths[1]],
              "native_training_views": 0 if native_train is None else len(native_train[0]),
              "native_validation_views": 0 if native_validation is None else len(native_validation[0]),
              "native_validation_seeds": validation_seeds, "distance_finetune": args.distance_finetune,
              "positive_views": len(positive), "negative_views": len(negative), "epochs": []}
    if args.distance_finetune:
        report["initial_native"] = next(row for row in choices(base.scene.pedestrians, native_validation) if not row["offset"])
        report["initial_recorded"] = next(row for row in choices(base.scene.pedestrians, validation) if not row["offset"])
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for selected in positive[torch.randperm(len(positive))].split(12):
            indices = torch.cat((selected, negative[torch.randint(len(negative), (len(selected),))]))
            batch = tuple(item[indices] for item in train)
            loss = loss_for_batch(model, batch, distance_finetune=args.distance_finetune)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(selected)
        recorded = choices(model, validation)
        native = recorded if native_validation is None else choices(model, native_validation)
        scores = [0.45 * routine["f1"] + 0.55 * exact["f1"] for routine, exact in zip(recorded, native, strict=True)]
        if args.distance_finetune:
            scores = [0.75 * score + 0.25 * row["distant_true_positive"] / max(1, row["distant_pixels"])
                      for score, row in zip(scores, native, strict=True)]
        index = int(np.argmax(scores))
        row = {"epoch": epoch, "loss": total / len(positive), "recorded": recorded[index], "native": native[index]}
        report["epochs"].append(row)
        print(row, flush=True)
        if scores[index] > best:
            best = scores[index]
            report["selected_epoch"] = epoch
            model.score_offset.fill_(recorded[index]["offset"])
            payload["scene"].update({f"pedestrians.{name}": weights.clone() for name, weights in model.state_dict().items()})
            payload["pedestrian_surfaces"] = PEDESTRIAN_SURFACES
            _save_checkpoint(payload, args.output / "pedestrian-surfaces.pt")
            model.score_offset.zero_()
        write_json(args.output / "perception-training.json", report)


if __name__ == "__main__":
    main()
