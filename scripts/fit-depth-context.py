"""Learn image context for applying a trained camera depth adjustment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_world import CONTEXT_DEPTH_REFINEMENT, SemanticDriver


@torch.inference_mode()
def features(scene, images):
    features = []
    residual = scene.depth_residual
    for batch in torch.from_numpy(images).split(4):
        log_depth = scene.depth.log_depth(batch)
        probabilities = scene.classify(batch, log_depth.exp()).softmax(2)
        hidden = residual.refinement_features(batch, log_depth, probabilities, scene.depth.rays)
        features.append(residual.context_features(hidden))
    return torch.cat(features).numpy()


def reference_features(scene, directory):
    features_by_seed = []
    for path in sorted(directory.glob("seed-*/camera.npy")):
        images = np.load(path, mmap_mode="r", allow_pickle=False)
        selected = np.linspace(0, len(images) - 1, min(len(images), 12)).round().astype(int)
        features_by_seed.append(features(scene, images[selected].copy()))
    if not features_by_seed:
        raise ValueError(f"No recorded camera data in {directory}.")
    return np.concatenate(features_by_seed)


def range_summary(values):
    return {"count": len(values), "min": float(values.min()), "mean": float(values.mean()), "max": float(values.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "calibrated", "native", "replayed", "train-recordings", "validation-recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--validation-ticks", type=int, nargs="+", required=True)
    parser.add_argument("--validation-progress", type=float, nargs="+", default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(41813)
    scene = SemanticDriver(args.baseline, "cpu").scene
    poses = json.loads((args.native / "capture.json").read_text())["poses"]
    native_val = np.array([row.get("replay_tick") in args.validation_ticks or
                           row.get("reference_progress_m") in args.validation_progress for row in poses])
    with np.load(args.native / "supervision.npz", allow_pickle=False) as source:
        native = features(scene, source["rgb"])
    with np.load(args.replayed, allow_pickle=False) as source:
        replay = features(scene, source["rgb"])
        replay_val = np.isin(source["ticks"], args.validation_ticks)
    positive = np.concatenate((native[~native_val], replay[~replay_val]))
    negative = reference_features(scene, args.train_recordings)
    external = reference_features(scene, args.validation_recordings)
    known = torch.from_numpy(np.concatenate((positive, negative)))
    avg, spread = known.mean(0), known.std(0).clamp_min(.015)
    target = torch.cat((torch.ones(len(positive), 1), torch.zeros(len(negative), 1)))
    importance = torch.ones_like(target)
    importance[:len(positive)] = len(negative) / len(positive)
    layer = torch.nn.Linear(known.shape[1], 1)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.015, weight_decay=.025)
    normalized = (known - avg) / spread
    for _ in range(280):
        loss = F.binary_cross_entropy_with_logits(layer(normalized), target, weight=importance)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        weight = layer.weight / spread
        bias = layer.bias - weight @ avg
        metrics = {}
        for name, samples in (("train_curve", positive), ("withheld_native_curve", native[native_val]),
                              ("withheld_replayed_curve", replay[replay_val]), ("reference_validation", external)):
            values = F.linear(torch.from_numpy(samples), weight, bias).sigmoid()
            metrics[name] = range_summary(values)
    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
    calibrated = torch.load(args.calibrated, map_location="cpu", weights_only=True)
    for parameter in ("weight", "bias"):
        source = f"depth_residual.layers.{len(scene.depth_residual.layers) - 1}.{parameter}"
        if source not in baseline["scene"]:
            raise ValueError("The depth network does not match the contextual calibration script.")
        baseline["scene"][f"depth_residual.context_adjustment.{parameter}"] = calibrated["scene"][source] - baseline["scene"][source]
    baseline["scene"]["depth_residual.context_gate.weight"] = weight
    baseline["scene"]["depth_residual.context_gate.bias"] = bias
    baseline["depth_refinement"] = CONTEXT_DEPTH_REFINEMENT
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(baseline, args.output / "candidate.pt")
    SemanticDriver(args.output / "candidate.pt", "cpu")
    write_json(args.output / "context.json", metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
