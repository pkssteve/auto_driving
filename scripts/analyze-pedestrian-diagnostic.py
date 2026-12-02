"""Compare one frozen policy with predicted and reference pedestrian inputs."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from avlab.camera_rig import DEPTH_STRIDE, MODEL_Y_2025, policy_camera_names
from avlab.pedestrian_training import project_pedestrian_reference
from avlab.route_control import MAX_SPEED
from avlab.semantic_labels import PEDESTRIAN
from avlab.semantic_world import SemanticDriver, decode_pedals, pedestrian_motion_features
from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE
from avlab.world_view import PANEL_SIZE, overhead_view

MODES = ("predicted", "reference_label", "reference_label_and_depth")
STAGES = ("approach", "occupied", "clear")


def perception_metrics(scene, view, reference, depth, probabilities, mask):
    predicted = probabilities.argmax(0) == PEDESTRIAN
    soft = scene.pedestrian_pixels(probabilities)
    count = int(mask.sum())
    if not count:
        raise ValueError("The reference image has no visible pedestrian pixels.")
    rays = scene.depth.rays[view][mask]
    origin = scene.depth.origins[view, 0, 0]
    estimated_xyz = (origin + rays * depth[mask][:, None]).mean(0)
    reference_xyz = (origin + rays * reference[mask][:, None]).mean(0)
    union = (predicted | mask).sum()
    return {
        "reference_pixels": count, "argmax_true_positive": int((predicted & mask).sum()),
        "argmax_false_positive": int((predicted & ~mask).sum()),
        "argmax_recall": float((predicted & mask).sum() / count),
        "argmax_iou": float((predicted & mask).sum() / union),
        "soft_true_positive": int((soft & mask).sum()),
        "soft_false_positive": int((soft & ~mask).sum()),
        "soft_recall": float((soft & mask).sum() / count),
        "mean_pedestrian_probability_on_mask": float(probabilities[PEDESTRIAN][mask].mean()),
        "reference_depth_median_m": float(reference[mask].median()),
        "estimated_depth_median_m": float(depth[mask].median()),
        "depth_mae_m": float((depth[mask] - reference[mask]).abs().mean()),
        "reference_surface_xyz_m": reference_xyz.tolist(),
        "surface_xyz_at_estimated_depth_m": estimated_xyz.tolist(),
        "surface_centroid_error_m": float((estimated_xyz - reference_xyz).norm()),
    }, soft


def project_intervention(scene, depth, probabilities, view, mask, reference, mode):
    if mode != "predicted":
        return project_pedestrian_reference(scene, depth, probabilities, view, mask,
                                            reference if mode == "reference_label_and_depth" else None)
    confidence, labels = probabilities.max(2)
    return scene.project(depth, labels, confidence), scene.pedestrian_support(depth, probabilities)


def strongest_corridor_support(support):
    axes = (
        origin + (torch.arange(count) + 0.5) * size
        for origin, count, size in zip(GRID_ORIGIN, (GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0]), VOXEL_EDGE)
    )
    x, y, z = axes
    field = support[0][(z >= -0.5) & (z < 2.5)][:, (x >= 2.25) & (x < 21)][:, :, y.abs() < 1.5]
    return float(field.max() / 255)


def meets_threshold(stage, throttle, brake):
    if stage == "approach":
        return brake > 0.1
    if stage == "occupied":
        return throttle <= 0.05 and brake > 0.1
    return throttle > 0.05 and brake <= 0.1


@torch.inference_mode()
def evaluate_pose(driver, data, previous):
    metadata = json.loads(data["metadata"].item())
    camera_names = tuple(metadata["camera_names"])
    if camera_names != policy_camera_names(MODEL_Y_2025):
        raise ValueError("Capture camera order does not match the checkpoint camera rig.")
    view = camera_names.index("front_main")
    images = torch.from_numpy(data["rgb"]).unsqueeze(0)
    reference = torch.from_numpy(data["reference_depth_cm"].astype(np.float32)) / 100
    mask = torch.from_numpy(data["pedestrian_mask"])
    depth, probabilities = driver.scene.surfaces(images)
    geometry = driver.scene.depth.reconstruct(depth)
    stats, predicted_mask = perception_metrics(driver.scene, view, reference, depth[0, view],
                                               probabilities[0, view], mask)
    outputs = {}
    projections = []
    speed = torch.tensor([metadata["speed_mps"] / MAX_SPEED])
    brake_history = torch.full_like(driver.brake_history, metadata["prior_brake"])
    for mode in MODES:
        semantics, support = project_intervention(driver.scene, depth, probabilities, view, mask, reference, mode)
        if mode not in previous:
            motion = pedestrian_motion_features(support)
        else:
            earlier, prior = previous[mode]
            elapsed = metadata["time_s"] - prior["time_s"]
            travelled = (metadata["speed_mps"] + prior["speed_mps"]) * elapsed / 2
            motion = pedestrian_motion_features(support, earlier, elapsed_s=torch.tensor([elapsed]),
                                                travel_m=torch.tensor([travelled]))
        previous[mode] = support, metadata
        action = driver.policy(geometry, semantics, speed, motion, brake_history)
        steering, accelerator, brake = decode_pedals(action, signed=driver.signed_pedals)[0].tolist()
        outputs[mode] = {
            "steering": steering, "accelerator": accelerator, "friction_brake": brake,
            "passes_threshold": meets_threshold(metadata["name"], accelerator, brake),
            "peak_pedestrian_support_in_forward_corridor": strongest_corridor_support(support),
        }
        if mode != "reference_label":
            projections.append(overhead_view(geometry[0].numpy(), semantics[0].numpy()))
    return ({**metadata, "perception": stats, "policy": outputs},
            (data["rgb"][view], mask.numpy(), predicted_mask.numpy()), projections)


def zoom_overlay(rgb, mask, predicted):
    channels = np.zeros((*mask.shape, 4), dtype=np.uint8)
    channels[mask] = (110, 235, 143, 215)
    channels[predicted] = (242, 104, 185, 195)
    channels[mask & predicted] = (246, 213, 94, 220)
    image = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.fromarray(channels).resize(image.size, Image.Resampling.NEAREST)
    combined = Image.alpha_composite(image, overlay)
    locations = np.argwhere(mask)
    row, column = locations.mean(0) * DEPTH_STRIDE
    return combined.crop((int(column) - 29, int(row) - 20, int(column) + 29, int(row) + 20)).resize(
        (290, 200), Image.Resampling.NEAREST)


def write_montage(destination, rows, samples):
    width, card_w, card_h = 991, 306, 346
    count = (len(rows) + len(STAGES) - 1) // len(STAGES)
    image = Image.new("RGB", (width, 105 + count * card_h), "#151c28")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=22)
    body = ImageFont.load_default(size=14)
    draw.text((21, 16), "Town04 / Front main pedestrian perception", font=title, fill="#f6f7fa")
    draw.text((21, 53), "CARLA reference", font=body, fill="#6eeb8f")
    draw.text((177, 53), "RGB model support", font=body, fill="#f268b9")
    draw.text((348, 53), "Both", font=body, fill="#f6d55e")
    draw.text((442, 53), "Each view is cropped around the labeled pedestrian.", font=body, fill="#c9d4e4")
    for index, (row, sample) in enumerate(zip(rows, samples, strict=True)):
        x, y = 16 + index % len(STAGES) * 322, 82 + index // len(STAGES) * card_h
        draw.rounded_rectangle((x, y, x + card_w, y + 332), radius=8, fill="#222c3c")
        draw.text((x + 8, y + 8), f'{row["seed"]} / {row["name"]} / gap {row["route_gap_m"]:.1f} m',
                  font=body, fill="#f6f7fa")
        image.paste(zoom_overlay(*sample).convert("RGB"), (x + 8, y + 32))
        stats = row["perception"]
        draw.text((x + 8, y + 241), f'Support recall {stats["soft_recall"]:.0%}   Depth MAE {stats["depth_mae_m"]:.1f} m',
                  font=body, fill="#c9d4e4")
        draw.text((x + 195, y + 264), "throttle", font=body, fill="#c9d4e4")
        draw.text((x + 253, y + 264), "brake", font=body, fill="#c9d4e4")
        for offset, (mode, label) in enumerate(zip(MODES, ("RGB only", "Reference label", "Reference label + depth"), strict=True)):
            policy = row["policy"][mode]
            draw.text((x + 8, y + 282 + 14 * offset), label, font=body, fill="#c9d4e4")
            color = "#6eeb8f" if policy["passes_threshold"] else "#ffad9f"
            draw.text((x + 203, y + 282 + 14 * offset), f'{policy["accelerator"]:.2f}', font=body, fill=color)
            draw.text((x + 255, y + 282 + 14 * offset), f'{policy["friction_brake"]:.2f}', font=body, fill=color)
    image.save(destination)


def write_overhead_comparison(destination, rows, worlds):
    panel_w, panel_h = PANEL_SIZE
    group_w = 2 * panel_w + 12
    group_h = panel_h + 48
    seed_count = len(rows) // len(STAGES)
    image = Image.new("RGB", (28 + len(STAGES) * group_w, 65 + seed_count * group_h), "#151c28")
    draw = ImageDraw.Draw(image)
    draw.text((14, 14), "Pedestrian evidence in the ego-centered 3D grid", font=ImageFont.load_default(size=24),
              fill="#f6f7fa")
    draw.text((14, 45), "Only the front-main pedestrian label and depth are replaced in the comparison view.",
              font=ImageFont.load_default(size=14), fill="#c9d4e4")
    for index, (row, (rgb, reference)) in enumerate(zip(rows, worlds, strict=True)):
        x = 14 + index % len(STAGES) * group_w
        y = 70 + index // len(STAGES) * group_h
        label = f'{row["seed"]} / {row["name"]}'
        for offset, (panel, condition) in enumerate(((rgb, "RGB only"), (reference, "Front reference"))):
            left = x + offset * panel_w
            draw.text((left + 8, y), f"{label} / {condition}", font=ImageFont.load_default(size=14), fill="#f6f7fa")
            image.paste(panel, (left, y + 21))
    image.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    driver = SemanticDriver(args.checkpoint, "cpu")
    if not driver.policy.yield_history:
        raise ValueError("Use a pedestrian policy checkpoint with motion and brake history.")
    seeds = sorted({int(file.stem.split("-")[0]) for file in args.capture.glob("*-approach.npz")})
    if not seeds:
        raise ValueError("Capture directory has no staged diagnostic images.")
    rows, samples, worlds = [], [], []
    counts = Counter()
    for seed in seeds:
        previous = {}
        for stage in STAGES:
            with np.load(args.capture / f"{seed}-{stage}.npz", allow_pickle=False) as data:
                row, sample, projections = evaluate_pose(driver, data, previous)
            for mode in MODES:
                counts[mode, stage] += row["policy"][mode]["passes_threshold"]
            rows.append(row)
            samples.append(sample)
            worlds.append(projections)
    result = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "seeds": seeds, "views": rows[0]["camera_names"],
        "reference_view": "front_main", "town": "Town04", "staged_snapshots": True,
        "policy_geometry": "Unchanged RGB reconstruction for all three conditions.",
        "policy_history": "Same staged speed, time and prior brake for all conditions. Motion support is recomputed per condition.",
        "thresholds": {"approach": "brake > 0.10", "occupied": "throttle <= 0.05 and brake > 0.10",
                       "clear": "throttle > 0.05 and brake <= 0.10"},
        "passes_by_mode_and_stage": {mode: {stage: counts[mode, stage] for stage in STAGES} for mode in MODES},
        "rows": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    write_montage(args.output / "perception-comparison.png", rows, samples)
    write_overhead_comparison(args.output / "reconstruction-comparison.png", rows, worlds)


if __name__ == "__main__":
    main()
