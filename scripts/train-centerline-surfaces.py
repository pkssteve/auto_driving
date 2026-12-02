"""Train the 3D scene's centerline channel while keeping the driving policy fixed."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.centerline_surfaces import CENTERLINE_SURFACES, CenterlineSurfaces
from avlab.metrics import write_json
from avlab.semantic_labels import CENTERLINE, LANE_LINE
from avlab.semantic_world import SemanticDriver
from avlab.surround import CAMERA_NAMES


def class_targets(labels):
    targets = np.zeros_like(labels)
    targets[labels == LANE_LINE] = 1
    targets[labels == CENTERLINE] = 2
    targets[labels == 255] = 255
    return targets


def legacy_rows(root):
    for path in sorted(root.glob("*/semantic.npy")):
        labels = np.load(path, allow_pickle=False)
        rgb = np.load(path.with_name("camera.npy"), allow_pickle=False)
        for image, label in zip(rgb, labels, strict=True):
            for camera in range(len(CAMERA_NAMES)):
                if (label[camera] == 255).all():
                    continue
                full = np.full(image[camera].shape[:2], 255, dtype=np.uint8)
                full[::DEPTH_STRIDE, ::DEPTH_STRIDE] = label[camera]
                yield image[camera], full


def train_pool(captures, training, legacy, negatives):
    images = list(captures["rgb"][training])
    labels = list(captures["labels"][training])
    for root in legacy:
        for rgb, target in legacy_rows(root):
            images.append(rgb)
            labels.append(target)
    for path in negatives:
        # The caller supplies divided-road recordings with no shared, opposing lane boundary.
        with np.load(path, allow_pickle=False) as data:
            frames = data["rgb"]
        if frames.ndim != 5 or frames.shape[1] != len(CAMERA_NAMES):
            raise ValueError(f"{path} must be an exterior rig recording.")
        views = np.unique(captures["view"][training])
        sample = frames[np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)][:, views]
        for rgb in sample.reshape(-1, *frames.shape[2:]):
            images.append(rgb)
            labels.append(np.full(rgb.shape[:2], 255, dtype=np.uint8))
    targets = class_targets(np.stack(labels))
    # Use the divided road exposures to supervise the centerline probability only.
    no_centerline = (targets == 255).all(axis=(1, 2))
    return torch.from_numpy(np.stack(images)), torch.from_numpy(targets), torch.from_numpy(no_centerline)


def crop(grid):
    return grid[:, :4, 18:42].amax(1) > 0


@torch.inference_mode()
def ground_truth(model, scene, depth, views, target):
    return torch.cat([
        crop(model.lift(scene.depth, (label == CENTERLINE)[None, None].float(),
                        view[None], meters[None, None]))
        for view, label, meters in zip(views, target, depth, strict=True)
    ])


def metrics(prediction, truth):
    found = int((prediction & truth).sum())
    estimated = int(prediction.sum())
    expected = int(truth.sum())
    negative = ~truth.flatten(1).any(1)
    false_cells = int(prediction[negative].sum())
    return dict(precision=found / max(estimated, 1), recall=found / max(expected, 1),
                f1=2 * found / max(estimated + expected, 1), true_cells=expected, predicted_cells=estimated,
                false_cells_on_negative_exposures=false_cells,
                negative_exposures=int(negative.sum()),
                exposures_with_detection=int(prediction.flatten(1).any(1).sum()))


@torch.inference_mode()
def predicted_cells(model, scene, images, views, threshold):
    scores = model(images).softmax(1)[:, 2]
    cells = []
    for confidence, view in zip(scores, views, strict=True):
        score = torch.where(confidence >= threshold, confidence, 0.)
        cells.append(crop(model.lift(scene.depth, score[None, None], view[None])))
    return torch.cat(cells)


@torch.inference_mode()
def original_cells(model, scene, images, views):
    batch, _, _, _ = images.shape
    frames = images.new_zeros((batch, len(CAMERA_NAMES), *images.shape[1:]))
    index = torch.arange(batch)
    frames[index, views] = images
    _, probabilities = scene.surfaces(frames)
    baseline = probabilities[index, views]
    score = baseline[:, CENTERLINE] * (baseline.argmax(1) == CENTERLINE)
    full = score.new_zeros(images.shape[:3])
    full[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE] = score
    cells = [crop(model.lift(scene.depth, image[None, None], view[None]))
             for image, view in zip(full, views, strict=True)]
    return torch.cat(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--photos", type=Path, action="append", required=True)
    parser.add_argument("--legacy", type=Path, action="append", default=[])
    parser.add_argument("--negative-capture", type=Path, action="append", default=[])
    parser.add_argument("--validation-road", type=int, nargs="+", default=[29])
    parser.add_argument("--test-road", type=int, nargs="+", default=[17, 38])
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if set(args.validation_road) & set(args.test_road) or args.steps < 30:
        parser.error("Use separate validation and test roads and at least 30 training steps.")
    torch.set_num_threads(2)
    torch.manual_seed(9102)
    arrays = []
    for path in args.photos:
        with np.load(path, allow_pickle=False) as file:
            arrays.append({key: file[key] for key in ("rgb", "depth_cm", "labels", "road", "view")})
    data = {key: np.concatenate([file[key] for file in arrays]) for key in arrays[0]}
    validation = np.isin(data["road"], args.validation_road)
    test = np.isin(data["road"], args.test_road)
    training = ~(validation | test)
    if not training.any() or not validation.any() or not test.any():
        parser.error("The recordings must include training, validation, and test roads.")
    if not set(args.validation_road + args.test_road).issubset(set(data["road"])):
        parser.error("One or more specified validation or test roads is missing.")
    views = set(data["view"][training])
    if not set(data["view"][validation | test]).issubset(views):
        parser.error("Every evaluation view must be represented in training.")
    model = CenterlineSurfaces()
    model.views[sorted(views)] = True
    driver = SemanticDriver(args.checkpoint, "cpu")
    if not driver.voxel_ground_projection or driver.scene.centerlines is not None:
        parser.error("Initialize from a ground-projected voxel checkpoint without a centerline head.")
    scene = driver.scene
    train_images, train_targets, separate_negatives = train_pool(data, training, args.legacy, args.negative_capture)
    assessments = {}
    masks = [("validation", validation), *[(f"road-{road}", data["road"] == road) for road in args.test_road]]
    for name, mask in masks:
        images, cameras, target = (torch.from_numpy(data[key][mask]) for key in ("rgb", "view", "labels"))
        depth = torch.as_tensor(data["depth_cm"][mask], dtype=torch.float32) / 100
        truth = ground_truth(model, scene, depth, cameras, target)
        assessments[name] = (images, cameras, truth)
    if not assessments["validation"][-1].any():
        parser.error("Validation requires visible centerline points in the policy's forward 3D grid.")
    original = {name: original_cells(model, scene, images, cameras)
                for name, (images, cameras, _) in assessments.items()}
    report = {"training_exposures": len(train_images), "native_training_roads": sorted(set(data["road"][training].tolist())),
              "validation_roads": args.validation_road, "test_roads": args.test_road,
              "views": [name for idx, name in enumerate(CAMERA_NAMES) if idx in views],
              "original": {name: metrics(original[name], truth) for name, (_, _, truth) in assessments.items()},
              "iterations": []}
    args.output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    weights = torch.tensor((.025, 1.5, 9.))
    best = -1.
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(train_images), (8,))
        images = train_images[ids].float()
        images *= .80 + .40 * torch.rand((len(images), 1, 1, 1))
        images += torch.rand((len(images), 1, 1, 1)) * 22 - 11
        logits = model(images.clamp(0, 255))
        empty = separate_negatives[ids]
        ordinary = ~empty
        losses = []
        if ordinary.any():
            losses.append(F.cross_entropy(logits[ordinary], train_targets[ids[ordinary]].long(),
                                          weight=weights, ignore_index=255))
        if empty.any():
            confidence = logits[empty].softmax(1)[:, 2]
            hardest = confidence.flatten(1).topk(128).values
            losses.append(.15 * (-torch.log1p(-hardest.clamp_max(.999))).mean())
        optimizer.zero_grad(set_to_none=True)
        torch.stack(losses).sum().backward()
        optimizer.step()
        if step % 30 == 0 or step == args.steps:
            images, cameras, truth = assessments["validation"]
            candidates = [(metrics(predicted_cells(model, scene, images, cameras, confidence), truth), confidence)
                          for confidence in (.25, .35, .45, .55, .65, .75, .85, .90, .95, .97, .99)]
            score, threshold = max(candidates, key=lambda entry: (entry[0]["f1"], entry[0]["precision"], entry[1]))
            report["iterations"].append({"step": step, "threshold": threshold, **score})
            if score["f1"] > best:
                best = score["f1"]
                model.confidence.fill_(threshold)
                torch.save(model.state_dict(), args.output / "surfaces.pt")
                report["selected_step"] = step
                report["selected_threshold"] = threshold
            write_json(args.output / "training.json", report)
            print(report["iterations"][-1], flush=True)
    model.load_state_dict(torch.load(args.output / "surfaces.pt", weights_only=True))
    report["candidate"], report["deployed"] = {}, {}
    for name, (images, cameras, truth) in assessments.items():
        estimated = predicted_cells(model, scene, images, cameras, float(model.confidence))
        report["candidate"][name] = metrics(estimated, truth)
        report["deployed"][name] = metrics(estimated | original[name], truth)
    write_json(args.output / "training.json", report)
    payload = torch.load(args.checkpoint, weights_only=True)
    payload["centerline_surfaces"] = CENTERLINE_SURFACES
    payload["scene"].update({f"centerlines.{key}": value for key, value in model.state_dict().items()})
    pending = args.output / "candidate.pending.pt"
    torch.save(payload, pending)
    pending.replace(args.output / "candidate.pt")
    SemanticDriver(args.output / "candidate.pt", "cpu")


if __name__ == "__main__":
    main()
