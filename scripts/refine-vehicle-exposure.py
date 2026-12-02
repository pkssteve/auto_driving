"""Refit the vehicle score under exposure variation while preserving scene geometry."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, VEHICLE
from avlab.semantic_world import SemanticDriver


def light_variants(rgb):
    light = np.asarray(rgb, dtype=np.float32) / 255
    yield rgb
    for gamma, gain in ((1.15, .70), (1.30, .50)):
        yield np.rint(light ** gamma * gain * 255).astype(np.uint8)


def in_corridor(points):
    x, y, z = points.unbind(-1)
    return (x >= 2.25) & (x < 18.) & (y.abs() <= 1.5) & (z >= -.5) & (z < 2.25)


@torch.no_grad()
def materialize(scene, rgb, centimeters, categories):
    image = torch.from_numpy(rgb)[None]
    labels = torch.from_numpy(categories)[None].long()
    reference = torch.from_numpy(centimeters.astype(np.float32))[None].div(100).clamp(.25, MAX_DEPTH_METERS)
    depth, probs = scene.surfaces(image)
    features = scene.foreground_inputs(image, depth, probs)
    logits, estimate = scene.foreground(features, probs.movedim(2, -1), depth)
    scores = probs[:, :, VEHICLE].clamp_min(1e-9).log()
    alternatives = torch.cat((logits[..., :VEHICLE], logits[..., VEHICLE + 1:]), dim=-1).logsumexp(-1)
    hidden = scene.foreground.layers[:-1](features)
    expected = in_corridor(scene.depth.origins + scene.depth.rays * reference.unsqueeze(-1))
    projected = in_corridor(scene.depth.origins + scene.depth.rays * estimate.unsqueeze(-1))
    return hidden, scores - alternatives, logits, estimate, reference, labels, expected, projected


@torch.no_grad()
def training_rows(scene, records, select, rng):
    for record in records:
        rgb, depth, labels = record
        for exposure, image in enumerate(light_variants(rgb)):
            hidden, bias, logits, _, _, semantic, expected, projected = materialize(scene, image, depth, labels)
            valid = semantic < len(CLASSES)
            positive = (semantic == VEHICLE) & expected
            anchor = (semantic == VEHICLE) & ~projected & ~expected
            negative = valid & ~positive & projected
            hard_negative = negative & (logits.argmax(dim=-1) == VEHICLE)
            ordinary = valid & ~negative & ~positive & ~anchor
            groups = (positive, hard_negative, negative & ~hard_negative, anchor, ordinary)
            picks = torch.cat([select(mask.flatten(), count, rng)
                               for mask, count in zip(groups, (700, 1000, 500, 250, 450), strict=True)])
            probability = logits.softmax(-1)[..., VEHICLE]
            full = (hidden.flatten(0, -2)[picks], bias.flatten()[picks], positive.flatten()[picks],
                    (anchor | ordinary).flatten()[picks], probability.flatten()[picks])
            yield exposure, full


@torch.no_grad()
def evaluate(scene, head, samples, corridor):
    rates = {"reference": 0, "near_matches": 0, "unsupported": 0, "projected_vehicle_pixels": 0}
    for hidden, bias, logits, estimate, reference, labels, _, projected in samples:
        changed = logits.clone()
        old_alternatives = torch.cat((logits[..., :VEHICLE], logits[..., VEHICLE+1:]), dim=-1).logsumexp(-1)
        # The alternative class logits and projected depths remain fixed.
        changed[..., VEHICLE] = head(hidden).squeeze(-1) + bias + old_alternatives
        confidence, classified = changed.softmax(-1).max(-1)
        estimated = corridor(scene.project(estimate, classified, confidence))[:, VEHICLE] >= 36
        labels = labels.masked_fill(labels >= len(CLASSES), 0)
        native = corridor(scene.project(reference, labels))[:, VEHICLE] > 0
        neighbor = F.max_pool3d(estimated.float()[:, None], 3, stride=1, padding=1)[:, 0].bool()
        near_native = F.max_pool3d(native.float()[:, None], 3, stride=1, padding=1)[:, 0].bool()
        rates["reference"] += int(native.sum())
        rates["near_matches"] += int((neighbor & native).sum())
        rates["unsupported"] += int((estimated & ~near_native).sum())
        rates["projected_vehicle_pixels"] += int(((classified == VEHICLE) & (confidence * 255 >= 36) & projected).sum())
    return rates


def recordings(helper, folders, count):
    return [row for path in folders for row in helper["recorded_samples"](path, count)]


def paired_native_samples(helper, labels, report):
    poses, supervision = helper["native_capture"](labels)
    metadata = json.loads((labels / "capture.json").read_text())
    episode, = json.loads(report.read_text())["results"]
    if metadata["seed"] != episode["seed"] or metadata["capture_mode"] not in ("action_replay", "recorded_transforms"):
        raise ValueError("Native labels must come from poses of the matching recorded episode.")
    filename = f"{episode['scenario']}-{episode['controller']}-{episode['seed']}-cameras.npz"
    with np.load(report.parent / filename, allow_pickle=False) as recorded:
        cameras = dict(zip(recorded["ticks"], recorded["rgb"], strict=True))
        if metadata["capture_mode"] == "recorded_transforms":
            transforms = dict(zip(recorded["ticks"], recorded["ego_transform_xyz_pitch_yaw_roll"], strict=True))
            for pose in poses:
                np.testing.assert_array_equal(pose["recorded_transform"], transforms[pose["replay_tick"]])
    return [(cameras[pose["replay_tick"]], *row[1:]) for pose, row in zip(poses, supervision, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "screening-native", "screening-report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train-archive", "validation-archive"):
        parser.add_argument(f"--{name}", type=Path, required=True, action="append")
    parser.add_argument("--train-native", type=Path, nargs=2, metavar=("LABELS", "REPORT"), action="append", default=[],
                        help="Train on labels collected at recorded poses using the original camera images.")
    parser.add_argument("--screening-name", default="road51_screen")
    parser.add_argument("--require-screening-improvement", action="store_true",
                        help="Require fewer unsupported vehicles on the independent native recording.")
    parser.add_argument("--validation-scale", type=float, action="append",
                        help="Test this fraction of a learned update against validation archives.")
    parser.add_argument("--vehicle-positive-weight", type=float, default=1.,
                        help="Weight positive vehicle pixels during training.")
    args = parser.parse_args()
    scales = args.validation_scale or [1.]
    if not all(0. < scale <= 1. for scale in scales):
        parser.error("Use validation update fractions above zero and at most one.")
    if not np.isfinite(args.vehicle_positive_weight) or args.vehicle_positive_weight <= 0.:
        parser.error("Use a finite positive weight for vehicle pixels.")
    chosen = (*args.train_archive, *args.validation_archive)
    if len({path.resolve() for path in chosen}) != len(chosen):
        parser.error("Training and validation archives must be separate.")
    if args.screening_name in ("normal", "darkened"):
        parser.error("The screening name must differ from the archive evaluation names.")
    if any(labels.resolve() == args.screening_native.resolve() or report.resolve() == args.screening_report.resolve()
           for labels, report in args.train_native):
        parser.error("Native training and screening must use different recordings.")
    torch.set_num_threads(1)
    torch.manual_seed(93022)
    rng = torch.Generator().manual_seed(93024)
    script = Path(__file__).parent
    helper = runpy.run_path(str(script / "train-foreground-surfaces.py"))
    corridor = runpy.run_path(str(script / "diagnose-foreground.py"))["corridor"]
    driver = SemanticDriver(args.checkpoint, "cpu")
    scene = driver.scene
    if scene.foreground is None or VEHICLE not in scene.foreground.classes():
        parser.error("Provide an existing foreground vehicle calibration.")
    train = recordings(helper, args.train_archive, 8)
    for labels, report in args.train_native:
        train.extend(paired_native_samples(helper, labels, report))
    validation = recordings(helper, args.validation_archive, 8)
    if not train or not validation:
        parser.error("Supply nonempty training and validation archives.")
    material = list(training_rows(scene, train, helper["subsample"], rng))
    original = scene.foreground.layers[-1]
    head = nn.Linear(original.in_features, 1)
    with torch.no_grad():
        head.weight.copy_(original.weight[:1])
        head.bias.copy_(original.bias[:1])
    start = {name: value.detach().clone() for name, value in head.state_dict().items()}
    archive = {"normal": [materialize(scene, *row) for row in validation],
               "darkened": [materialize(scene, tuple(light_variants(row[0]))[-1], *row[1:]) for row in validation]}
    screen = paired_native_samples(helper, args.screening_native, args.screening_report)
    matched = [materialize(scene, *row) for row in screen]
    tests = {**archive, args.screening_name: matched}
    args.output.mkdir(parents=True, exist_ok=False)
    reference = {name: evaluate(scene, head, samples, corridor) for name, samples in tests.items()}
    result = {"baseline": reference, "rounds": [], "selected": None, "training_exposures": len(train),
              "validation_exposures": len(validation), "screening_exposures": len(matched),
              "validation_scales": scales, "vehicle_positive_weight": args.vehicle_positive_weight,
              "train_archives": [str(p) for p in args.train_archive],
              "validation_archives": [str(p) for p in args.validation_archive],
              "native_training_pairs": [[str(path) for path in pair] for pair in args.train_native]}
    choice, score = None, -float("inf")
    for label, use_dim in (("original_light", False), ("varied_exposure", True)):
        head.load_state_dict(start)
        picked = [entry for exposure, entry in material if use_dim or exposure == 0]
        hidden, bias, target, anchor, prior = (torch.cat(rows) for rows in zip(*picked, strict=True))
        positive, negative, preserved = (mask.nonzero().flatten() for mask in (target, ~target & ~anchor, anchor))
        if not min(len(positive), len(negative), len(preserved)):
            parser.error("Training requires labelled leads, likely false positives, and preservation surfaces.")
        optimizer = torch.optim.AdamW(head.parameters(), lr=.0018, weight_decay=.002)
        rng.manual_seed(93027)
        for step in range(1, 301):
            pos, neg, keep = (pool[torch.randint(len(pool), (count,), generator=rng)]
                              for pool, count in zip((positive, negative, preserved), (384, 896, 256), strict=True))
            indices = torch.cat((pos, neg))
            scores = head(hidden[indices]).flatten() + bias[indices]
            aligned = F.binary_cross_entropy_with_logits(
                scores, target[indices].float(), pos_weight=scores.new_tensor(args.vehicle_positive_weight))
            preserve = F.binary_cross_entropy_with_logits(head(hidden[keep]).flatten() + bias[keep], prior[keep])
            loss = aligned + .55 * preserve
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (150, 300):
                continue
            trained = {name: value.detach().clone() for name, value in head.state_dict().items()}
            for scale in scales:
                blended = {name: torch.lerp(start[name], value, scale) for name, value in trained.items()}
                head.load_state_dict(blended)
                values = {name: evaluate(scene, head, samples, corridor) for name, samples in tests.items()}
                proposed = values["darkened"]
                original_values = reference["darkened"]
                ordinary = values["normal"]
                original_normal = reference["normal"]
                qualifies = (ordinary["near_matches"] >= original_normal["near_matches"]
                             and ordinary["unsupported"] <= original_normal["unsupported"] + 1
                             and proposed["near_matches"] >= original_values["near_matches"]
                             and proposed["unsupported"] < original_values["unsupported"])
                screen_gain = reference[args.screening_name]["unsupported"] - values[args.screening_name]["unsupported"]
                if args.require_screening_improvement:
                    qualifies &= screen_gain > 0 and values[args.screening_name]["near_matches"] >= reference[args.screening_name]["near_matches"]
                row = {"variant": label, "step": step, "scale": scale, "scores": values, "qualified": qualifies}
                result["rounds"].append(row)
                quality = original_values["unsupported"] - proposed["unsupported"]
                if args.require_screening_improvement:
                    quality += screen_gain
                if qualifies and quality > score:
                    choice, score = blended, quality
                    result["selected"] = {"variant": label, "step": step, "scale": scale}
                print(row, flush=True)
            head.load_state_dict(trained)
            write_json(args.output / "training.json", result)
    if choice is not None:
        with torch.no_grad():
            original.weight[:1].copy_(choice["weight"])
            original.bias[:1].copy_(choice["bias"])
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        payload["scene"] = scene.state_dict()
        torch.save(payload, args.output / "candidate.pt")


if __name__ == "__main__":
    main()
