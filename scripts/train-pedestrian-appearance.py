"""Calibrate the pedestrian classifier with empty-lane RGB and entry annotations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import DEPTH_STRIDE
from avlab.metrics import write_json
from avlab.semantic_labels import PEDESTRIAN
from avlab.semantic_world import PEDESTRIAN_CONFIDENCE, PEDESTRIAN_LABEL_RESIDUAL, SemanticDriver
from avlab.surround import _episode_directories, _save_checkpoint


@torch.no_grad()
def select_pixels(model, images, mask, depth, *, all_pixels=False):
    rows = []
    for start in range(0, len(images), 8):
        span = slice(start, start + 8)
        tensor = torch.from_numpy(images[span].copy())
        features = model.image_features(tensor)
        logits = model.label(features).flatten(1) - model.score_offset
        features = features.flatten(2).transpose(1, 2)
        if model.label_residual is not None:
            logits = logits + model.label_residual(features).squeeze(-1)
        positive = torch.from_numpy(mask[span].copy()).flatten(1)
        ranges = torch.from_numpy(depth[span].copy()).float().flatten(1) / 100
        if all_pixels:
            keep = torch.ones_like(positive)
        else:
            # Use the existing classifier to find the most suspicious background pixels.
            strongest = logits.masked_fill(positive, -torch.inf).topk(16, dim=1).indices
            keep = positive.clone()
            keep.scatter_(1, strongest, True)
        rows.append((features[keep], positive[keep], ranges[keep], logits[keep]))
    return tuple(torch.cat(column) for column in zip(*rows, strict=True))


def recording_pixels(model, folder):
    rows = []
    for path in _episode_directories(folder):
        labels = np.load(path / "semantic.npy", mmap_mode="r")
        mask = labels == PEDESTRIAN
        # Preserve all positive views and sample independent road backgrounds.
        positive = mask.any(axis=(2, 3))
        frame, view = np.nonzero(positive | ((np.arange(len(mask))[:, None] % 6) == 0))
        images = np.load(path / "camera.npy", mmap_mode="r")[frame, view]
        depth = np.load(path / "depth_cm.npy", mmap_mode="r")[frame, view]
        rows.append(select_pixels(model, images, mask[frame, view], depth))
    return tuple(torch.cat(column) for column in zip(*rows, strict=True))


def native_pixels(model, folders, validation_seeds):
    parts = [[], []]
    for folder in folders:
        for photo in sorted(folder.glob("*.npz")):
            seed = int(photo.stem.split("-")[0])
            with np.load(photo, allow_pickle=False) as data:
                mask = torch.from_numpy(data["pedestrian_mask"].astype(np.float32))
                mask = F.max_pool2d(mask[None, None], DEPTH_STRIDE).bool().numpy()[:, 0]
                parts[seed in validation_seeds].append((data["rgb"], mask[0], data["reference_depth_cm"]))
    batches = []
    for split, records in enumerate(parts):
        if not records:
            raise ValueError("Native foreground labels are needed on both train and validation splits.")
        images, mask, depth = (np.stack(column) for column in zip(*records, strict=True))
        batches.append(select_pixels(model, images, mask, depth, all_pixels=bool(split)))
    return batches


def annotated_pixels(model, manifests):
    exposures = []
    for manifest in manifests:
        metadata = json.loads(manifest.read_text())
        with np.load(manifest.parent / metadata["capture"], allow_pickle=False) as data:
            rgb = data["rgb"]
        groups = {}
        for row in metadata["annotations"]:
            image = rgb[row["exposure"], row["view"]][None]
            height, width = image.shape[1:3]
            mask = np.zeros((1, height // DEPTH_STRIDE, width // DEPTH_STRIDE), dtype=bool)
            for x, y in row["foreground_xy"]:
                if not 0 <= x < width or not 0 <= y < height:
                    raise ValueError(f"Foreground annotation is outside the RGB frame: {manifest}")
                mask[0, y // DEPTH_STRIDE, x // DEPTH_STRIDE] = True
            if not mask.any():
                raise ValueError(f"No foreground annotation for camera view: {manifest}")
            pixels = select_pixels(model, image, mask, np.zeros_like(mask, dtype=np.uint16), all_pixels=True)
            groups.setdefault(row["exposure"], []).append(pixels[0][pixels[1]])
        exposures.extend(torch.cat(views) for views in groups.values())
    if not exposures:
        raise ValueError("Entry manifests must contain foreground annotations.")
    return exposures


@torch.no_grad()
def corridor_pixels(scene, rgb):
    regions = []
    for row in rgb:
        depth, _ = scene.surfaces(torch.from_numpy(row.copy()).unsqueeze(0))
        x, y, z = (scene.depth.origins + scene.depth.rays * depth.unsqueeze(-1)).unbind(-1)
        regions.append((x >= 1.8) & (x <= 22) & (y.abs() <= 3.8) & (z >= -0.5) & (z <= 2.5))
    return torch.cat(regions).flatten()


@torch.no_grad()
def metrics(readout, pixels, offset):
    inputs, truth, depth, _ = pixels
    detected = (readout(inputs).flatten() - offset).sigmoid() >= PEDESTRIAN_CONFIDENCE
    distant = truth & (depth >= 11.0) & (depth <= 18.0)
    true_positive = int((truth & detected).sum())
    false_positive = int((~truth & detected).sum())
    positives = int(truth.sum())
    return {"true_positive": true_positive, "false_positive": false_positive, "positives": positives,
            "distant_true_positive": int((distant & detected).sum()), "distant_pixels": int(distant.sum()),
            "f1": 2 * true_positive / max(1, positives + true_positive + false_positive)}


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(38418)
    driver = SemanticDriver(args.checkpoint, "cpu")
    model = driver.scene.pedestrians
    if model is None:
        raise ValueError("Provide a checkpoint with a pedestrian appearance head.")
    offset = model.score_offset
    recorded = recording_pixels(model, args.train)
    native, validation = native_pixels(model, args.native, set(args.native_validation_seed))
    empty_frames = []
    for path in args.empty_capture:
        with np.load(path, allow_pickle=False) as capture:
            empty_frames.append(capture["rgb"])
    rgb = np.concatenate(empty_frames)
    views = rgb.reshape(-1, *rgb.shape[-3:])
    empty = np.zeros((len(views), views.shape[1] // DEPTH_STRIDE, views.shape[2] // DEPTH_STRIDE), dtype=bool)
    hard = select_pixels(model, views, empty, np.zeros_like(empty, dtype=np.uint16), all_pixels=True)
    region = corridor_pixels(driver.scene, rgb)
    corridor = tuple(column[region] for column in hard)

    head = torch.nn.Linear(model.label.in_channels, 1)
    with torch.no_grad():
        head.weight.copy_(model.label.weight.flatten(1))
        head.bias.copy_(model.label.bias)
    residual = model.label_residual
    if args.entry_residual:
        head.requires_grad_(False)
        if residual is None:
            residual = model.residual_head(model.label.in_channels)
    elif residual is not None:
        residual.requires_grad_(False)

    def readout(features):
        logits = head(features)
        return logits if residual is None else logits + residual(features)

    validation_before = metrics(readout, validation, offset)
    hard_before = metrics(readout, hard, offset)
    corridor_before = metrics(readout, corridor, offset)
    entry = annotated_pixels(model, args.entry_labels) if args.entry_labels else None
    foreground_logit = torch.logit(torch.tensor(PEDESTRIAN_CONFIDENCE))

    def entry_evidence():
        # A few well-supported rays per exposure suffice for reconstruction.
        # Coarse labels near a silhouette can blend clothes and background.
        return torch.cat([(readout(points).flatten() - offset).topk(min(2, len(points))).values
                          for points in entry])

    with torch.no_grad():
        missed_entry = int((entry_evidence() < foreground_logit).sum()) if entry is not None else 0
    train_inputs, mask, _, previous = (torch.cat(pair) for pair in zip(recorded, native, strict=True))
    positive_inputs, positive_prior = train_inputs[mask], previous[mask]
    ordinary_inputs, ordinary_prior = train_inputs[~mask], previous[~mask]
    hard_indices = hard[3].topk(min(2000, len(hard[3]))).indices
    hard_inputs = hard[0][hard_indices]
    hard_prior = hard[3][hard_indices]
    if args.focus_corridor:
        risky = corridor[3] >= foreground_logit - (1.2 if args.entry_residual else 0.35)
        if not risky.any():
            raise ValueError("No likely false pedestrian pixels in the approach corridor.")
        hard_inputs = corridor[0][risky]
        hard_prior = corridor[3][risky]
    base_weights = head.weight.detach().clone()
    fit_head = residual if args.entry_residual else head
    optimizer = torch.optim.AdamW(fit_head.parameters(), lr=0.002 if args.entry_residual else 0.001)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    log = {"initial_validation": validation_before, "initial_hard_capture": hard_before,
           "initial_corridor": corridor_before, "focus_corridor": args.focus_corridor,
           "fit_layer": "pedestrian label residual" if args.entry_residual else "pedestrian classification convolution",
           "selected_epoch": 0, "epochs": []}
    if entry is not None:
        log["entry_labels"] = {"files": list(map(str, args.entry_labels)), "exposures": len(entry),
                               "annotated_rays": sum(map(len, entry)), "initial_missing_evidence": missed_entry}
    best = (missed_entry, corridor_before["false_positive"] if args.focus_corridor else 0, hard_before["false_positive"])
    _save_checkpoint(payload, args.output / "pedestrian-appearance.pt")
    for epoch in range(1, args.epochs + 1):
        normal = torch.randint(len(ordinary_inputs), (4096,))
        positive_logits = readout(positive_inputs).flatten() - offset
        normal_logits = readout(ordinary_inputs[normal]).flatten() - offset
        hard_logits = readout(hard_inputs).flatten() - offset
        foreground_loss = (positive_prior.clamp_max(3) - positive_logits).relu().square().mean()
        continuity_loss = F.smooth_l1_loss(normal_logits, ordinary_prior[normal], beta=0.5)
        # For the entry correction, protect existing negatives while allowing
        # the model to retain scores it assigned before this experiment.
        ceiling = hard_prior.maximum(foreground_logit - 0.20) if args.entry_residual else -0.45
        hard_loss = (hard_logits - ceiling).relu().square().mean()
        loss = 2.5 * foreground_loss + 0.6 * continuity_loss + 2.0 * hard_loss
        if entry is not None:
            loss = loss + 2.0 * (foreground_logit + 0.25 - entry_evidence()).relu().square().mean()
        if args.entry_residual:
            peaks = (hard_logits - ceiling).relu().square()
            loss = loss + 8.0 * peaks.topk(min(32, len(peaks))).values.mean() + 1.5 * continuity_loss
        loss = loss + (head.weight - base_weights).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        native_metrics = metrics(readout, validation, offset)
        hard_metrics = metrics(readout, hard, offset)
        corridor_metrics = metrics(readout, corridor, offset)
        preserved = (native_metrics["distant_true_positive"] >= validation_before["distant_true_positive"] - 1
                     and native_metrics["f1"] >= validation_before["f1"] - 0.03)
        if entry is not None:
            with torch.no_grad():
                missed_entry = int((entry_evidence() < foreground_logit).sum())
            preserved &= corridor_metrics["false_positive"] <= corridor_before["false_positive"]
        row = {"epoch": epoch, "validation": native_metrics, "hard_capture": hard_metrics,
               "corridor": corridor_metrics,
               "validation_preserved": preserved}
        if entry is not None:
            row["missed_entry"] = missed_entry
        log["epochs"].append(row)
        score = (missed_entry, corridor_metrics["false_positive"] if args.focus_corridor else 0,
                 hard_metrics["false_positive"])
        if preserved and score < best:
            best = score
            log["selected_epoch"] = epoch
            payload["scene"]["pedestrians.label.weight"] = head.weight.detach().reshape_as(model.label.weight)
            payload["scene"]["pedestrians.label.bias"] = head.bias.detach()
            if args.entry_residual:
                payload["pedestrian_label_residual"] = PEDESTRIAN_LABEL_RESIDUAL
                for name, value in residual.state_dict().items():
                    payload["scene"][f"pedestrians.label_residual.{name}"] = value
            _save_checkpoint(payload, args.output / "pedestrian-appearance.pt")
        if epoch == 1 or epoch % 20 == 0 or log["selected_epoch"] == epoch:
            print(epoch, native_metrics, hard_metrics["false_positive"], log["selected_epoch"], flush=True)
        write_json(args.output / "appearance-training.json", log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--native", type=Path, action="append", required=True)
    parser.add_argument("--native-validation-seed", type=int, action="append", required=True)
    parser.add_argument("--empty-capture", type=Path, action="append", required=True)
    parser.add_argument("--entry-labels", type=Path, action="append", default=[],
                        help="Capture and RGB foreground coordinates annotated during pedestrian entry.")
    parser.add_argument("--entry-residual", action="store_true",
                        help="Train a nonlinear correction with the existing classifier frozen.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--focus-corridor", action="store_true", help="Prioritize false cues projected into the future path.")
    args = parser.parse_args()
    if args.entry_residual and not args.entry_labels:
        parser.error("--entry-residual requires --entry-labels.")
    train(args)


if __name__ == "__main__":
    main()
