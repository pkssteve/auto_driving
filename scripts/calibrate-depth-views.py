"""Measure small depth calibrations on held camera views of one synchronized scene."""

import argparse
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.dense_reconstruction import DenseReconstructor
from avlab.metrics import write_json
from avlab.surround import CAMERA_NAMES, vehicle_rays

MODES = {
    "linear_depth": (1, False, False), "linear_geometry": (5, False, False), "linear_rgb": (8, False, False),
    "network_geometry": (5, True, False), "network_rgb": (8, True, False), "network_near_rgb": (8, True, True),
}


def inputs(rgb, estimated, names):
    origins, rays = vehicle_rays(image_shape=tuple(rgb.shape[1:]))
    indices = [CAMERA_NAMES.index(name) for name in names]
    origins, rays = origins[indices], rays[indices]
    ground = (origins[..., 2]/(-rays[..., 2]).clamp_min(.01)).clamp(.25, MAX_DEPTH_METERS).log()
    colors = torch.from_numpy(rgb[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE]).float()/255
    return torch.cat((estimated.log().unsqueeze(-1), ground.unsqueeze(-1), rays, colors), dim=-1)


def fit(features, desired, physical, nonlinear, near, seed):
    center, scale = features.mean(0), features.std(0).clamp_min(0.05)
    entered = (features-center)/scale
    if not nonlinear:
        x = torch.cat((entered, torch.ones((len(entered), 1))), dim=-1)
        regularizer = 0.01*len(x)*torch.eye(x.shape[-1])
        regularizer[-1, -1] = 1e-4
        weights = torch.linalg.solve(x.T @ x + regularizer, x.T @ desired)
        return lambda value: (((value-center)/scale) @ weights[:-1] + weights[-1])
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(entered.shape[-1], 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(280):
        chosen = torch.randint(len(entered), (512,), generator=generator)
        predicted = model(entered[chosen]).flatten()
        loss = F.smooth_l1_loss(predicted, desired[chosen], reduction="none", beta=0.15)
        if near:
            loss = loss * (1.+2.*(physical[chosen] < 18.))
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        optimizer.step()
    return lambda value: model((value-center)/scale).flatten()


def scores(prediction, official, visible):
    error = (prediction-official).abs()[visible]
    close = (prediction-official).abs()[visible & (official < 20.)]
    return {"pixels": len(error), "median_absolute_m": float(error.median()),
            "within_1m_fraction": float((error <= 1.).float().mean()), "near_median_absolute_m": float(close.median())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "reference", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.capture, allow_pickle=False) as camera:
        full_rgb = camera["dense"]
    with np.load(args.reference, allow_pickle=False) as reference:
        names = tuple(reference["names"])
        rgb = reference["dense"]
        native = torch.from_numpy(reference["depth"][:, ::DEPTH_STRIDE, ::DEPTH_STRIDE].astype(np.float32)/100)
    selected = [CAMERA_NAMES.index(name) for name in names]
    if not np.array_equal(full_rgb[selected], rgb):
        raise ValueError("Use a depth capture matched to the original camera RGB.")
    base = DenseReconstructor(args.checkpoint).reconstruct(full_rgb).depth_m[selected].clone()
    source = inputs(rgb, base, names)
    visible = (native >= 0.25) & (native < MAX_DEPTH_METERS-0.1)
    original = {name: scores(base[index], native[index], visible[index]) for index, name in enumerate(names)}
    result = {"baseline": {"overall": scores(base, native, visible), "camera": original}}
    predictions = {}
    for mode, (width, nonlinear, near) in MODES.items():
        refined = base.clone()
        for index, name in enumerate(names):
            teaching = (torch.arange(len(names)) != index)[:, None, None] & visible
            predictor = fit(source[teaching][:, :width], native[teaching].log(), native[teaching], nonlinear, near, 7653+index)
            with torch.no_grad():
                log_depth = predictor(source[index, :, :, :width].reshape(-1, width)).reshape_as(base[index])
                refined[index] = log_depth.exp().clamp(0.25, MAX_DEPTH_METERS)
        predictions[mode] = refined
        result[mode] = {"overall": scores(refined, native, visible), "camera":
                        {name: scores(refined[index], native[index], visible[index]) for index, name in enumerate(names)}}
        print(mode, result[mode]["overall"], flush=True)
    winner = min(predictions, key=lambda key: result[key]["overall"]["median_absolute_m"])
    args.output.mkdir(exist_ok=False)
    write_json(args.output/"scores.json", {"scope": "hold out one camera at a time, training labels are native depth from the same scene",
                                          "choice_by_median_absolute_error": winner, "cases": result})
    if result[winner]["overall"]["median_absolute_m"] >= result["baseline"]["overall"]["median_absolute_m"]:
        return
    view = ((-2.8, -1.2, 2.75), (13., 0., 0.9))
    tools = runpy.run_path("scripts/render-textured-reconstruction.py")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.45), facecolor="#131a22", layout="constrained")
    for label, array, axis in zip(("RGB with learned depth", "RGB with calibration from two other views", "Simulator depth reference"),
                                  (base, predictions[winner], native), axes, strict=True):
        points, color = tools["surface_points"](rgb, array.numpy(), names)
        axis.imshow(tools["render"](points, color, *view), interpolation="nearest")
        axis.set_title(label, loc="left", color="white", fontsize=10)
        axis.set_axis_off()
    fig.savefig(args.output/"depth-calibration-comparison.png", dpi=110, facecolor=fig.get_facecolor())
    points, color = tools["surface_points"](rgb, predictions[winner].numpy(), names)
    tools["export_ply"](args.output/"calibrated-rgb-reconstruction.ply", points, color)


if __name__ == "__main__":
    main()
