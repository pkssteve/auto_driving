"""Learn how strongly to apply obstacle voxel fusion in an entire reconstructed scene."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.foreground_surfaces import ADAPTIVE_OBSTACLE_FUSION, OBSTACLE_VOXEL_FUSION, ObstacleVoxelFusion
from avlab.metrics import write_json
from avlab.semantic_labels import OBSTACLE
from avlab.semantic_world import SemanticDriver
from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE


@torch.inference_mode()
def recorded_hazards(source, calibrated, captures):
    scene = source.scene
    for path in captures:
        with np.load(path, allow_pickle=False) as capture:
            for frame in capture["rgb"]:
                rgb = torch.from_numpy(frame).unsqueeze(0)
                depth, probabilities = scene.surfaces(rgb)
                original = scene.surface_semantics(rgb, depth, probabilities,
                                                   ground=source.voxel_ground_projection)[:, OBSTACLE]
                features = scene.foreground_inputs(rgb, depth, probabilities)
                proposal = scene._project_calibration(calibrated, features, probabilities.movedim(2, -1), depth)
                yield original, proposal[:, OBSTACLE], 0.


def training_scenes(args, source, calibrated):
    here = Path(__file__).parent
    train = runpy.run_path(str(here / "train-obstacle-voxel-fusion.py"))
    recorded = runpy.run_path(str(here / "train-foreground-surfaces.py"))["recorded_samples"]
    corridor = runpy.run_path(str(here / "diagnose-foreground.py"))["corridor"]
    for folders, target in ((args.clear_archive, 1.), (args.hazard_archive, 0.)):
        for folder in folders:
            for original, proposal, *_ in train["materialize"](source, calibrated, recorded(folder, 10)):
                yield original, proposal, target
    for folders, known_hazard in ((args.native, False), (args.native_hazard, True)):
        for folder in folders:
            samples = train["native_examples"]([folder], set(args.holdout_ticks), held=False)
            for original, proposal, _, _, truth in train["materialize"](source, calibrated, samples):
                yield original, proposal, float(not (known_hazard or corridor(truth).any().item()))
    yield from recorded_hazards(source, calibrated, args.hazard_capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("clear-archive", "hazard-archive", "native", "native-hazard", "hazard-capture"):
        parser.add_argument(f"--{name}", type=Path, action="append", default=[])
    parser.add_argument("--holdout-ticks", type=int, nargs="+", default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(6019)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if payload.get("obstacle_voxel_fusion") != OBSTACLE_VOXEL_FUSION:
        parser.error("The checkpoint must contain the trained per-voxel fusion network.")
    source = SemanticDriver(args.baseline, "cpu")
    calibrated = SemanticDriver(args.checkpoint, "cpu").scene.obstacles
    fusion = ObstacleVoxelFusion(GRID_SHAPE, GRID_ORIGIN, VOXEL_EDGE, adaptive=True)
    existing = {name.removeprefix("obstacle_fusion."): value for name, value in payload["scene"].items()
                if name.startswith("obstacle_fusion.")}
    fusion.load_state_dict({**fusion.state_dict(), **existing})
    rows = [(fusion.scene_features(original, proposal).clone(), target)
            for original, proposal, target in training_scenes(args, source, calibrated)]
    if {target for _, target in rows} != {0., 1.}:
        parser.error("Supply both clear and hazardous training recordings.")
    features = torch.cat([row for row, _ in rows])
    positive = torch.tensor([target == 1. for _, target in rows])
    negative = ~positive
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"clear_frames": int(positive.sum()), "hazard_frames": int(negative.sum()), "candidates": []}
    payload["obstacle_voxel_fusion"] = ADAPTIVE_OBSTACLE_FUSION
    for penalty in (1.2, 2.7, 5.):
        torch.manual_seed(61250)
        fusion.scene_gate[0].reset_parameters()
        fusion.scene_gate[-1].reset_parameters()
        optimizer = torch.optim.AdamW(fusion.scene_gate.parameters(), lr=.012, weight_decay=.002)
        for step in range(1, 761):
            logits = fusion.scene_gate(features).squeeze(1)
            loss = (F.softplus(-logits[positive]).mean() + penalty * F.softplus(logits[negative]).mean()
                    + .001 * logits.square().mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step not in (320, 760):
                continue
            directory = args.output / f"gate-{int(penalty * 10)}-{step}"
            directory.mkdir()
            path = directory / "candidate.pt"
            payload["scene"].update({f"obstacle_fusion.{name}": value for name, value in fusion.state_dict().items()})
            torch.save(payload, path)
            row = {"path": str(path), "loss": float(loss.detach()),
                   "mean_clear_weight": float(logits[positive].detach().sigmoid().mean()),
                   "mean_hazard_weight": float(logits[negative].detach().sigmoid().mean())}
            report["candidates"].append(row)
            print(row, flush=True)
    write_json(args.output / "training.json", report)


if __name__ == "__main__":
    main()
