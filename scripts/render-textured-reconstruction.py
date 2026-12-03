"""Render RGB-colored camera surfaces and compare predicted with optional native depth."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.dense_reconstruction import DenseReconstructor
from avlab.metrics import write_json
from avlab.surround import CAMERA_NAMES, vehicle_rays


def surface_points(rgb, depth, names):
    origins, rays = vehicle_rays(image_shape=tuple(rgb.shape[1:]))
    used = [CAMERA_NAMES.index(name) for name in names]
    origins, rays = origins.numpy()[used], rays.numpy()[used]
    color = rgb[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE]
    points = origins + rays*depth[..., None]
    visible = np.isfinite(depth) & (depth >= 0.25) & (depth < 38.)
    visible &= (points[..., 0] > 1.) & (points[..., 0] < 31.) & (abs(points[..., 1]) < 16.)
    visible &= (points[..., 2] > -0.8) & (points[..., 2] < 9.)
    return points[visible], color[visible]


def render(points, colors, position, target, *, width=576, height=346):
    position = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64)-position
    forward /= np.linalg.norm(forward)
    horizontal = np.cross((0., 0., 1.), forward)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(forward, horizontal)
    relative = points-position
    distance = relative @ forward
    keep = distance > 0.25
    relative, distance, colors = relative[keep], distance[keep], colors[keep]
    focal = width/(2*np.tan(np.deg2rad(84/2)))
    u = np.round(width/2 + focal*(relative @ horizontal)/distance).astype(np.int64)
    v = np.round(height/2 - focal*(relative @ vertical)/distance).astype(np.int64)
    ids, depth, frames = [], [], []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = u+dx, v+dy
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            ids.append(y[valid]*width+x[valid])
            depth.append(distance[valid] + 0.006*(dx*dx+dy*dy))
            frames.append(colors[valid])
    projected = np.concatenate(ids)
    values = np.concatenate(depth)
    source = np.concatenate(frames)
    # Keep the closest camera surface per pixel, so background colour cannot cover an object.
    order = np.lexsort((values, projected))
    ordered = projected[order]
    closest = np.concatenate(([True], ordered[1:] != ordered[:-1])) if len(ordered) else np.array([], dtype=bool)
    canvas = np.full((height*width, 3), (19, 26, 34), dtype=np.uint8)
    canvas[ordered[closest]] = source[order[closest]]
    return canvas.reshape(height, width, 3)


def export_ply(path, position, color):
    indices = np.floor(position / (0.375, 0.375, 0.25)).astype(np.int32)
    _, first = np.unique(indices, return_index=True, axis=0)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    rows = np.empty(len(first), dtype=fields)
    for axis, coordinate in zip(("x", "y", "z"), position[first].T, strict=True):
        rows[axis] = coordinate
    for label, channel in zip(("red", "green", "blue"), color[first].T, strict=True):
        rows[label] = channel
    with path.open("xb") as stream:
        stream.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n"
                     "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                     "property uchar green\nproperty uchar blue\nend_header\n".encode("ascii"))
        rows.tofile(stream)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.capture, allow_pickle=False) as source:
        if tuple(source["names"]) != CAMERA_NAMES:
            raise ValueError("Expected all eight calibrated RGB input views.")
        rgb = source["dense"]
        frame = int(source["frame"])
    reference = None
    names = ("front_wide", "front_main", "front_bumper")
    indices = [CAMERA_NAMES.index(name) for name in names]
    context = {"camera_frame": frame, "used_for_front_display": list(names), "depth_source": "learned from RGB"}
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as captured:
            if tuple(captured["names"]) != names:
                raise ValueError("Reference must contain the three forward-facing cameras in rig order.")
            actual = captured["dense"]
            context["reference_capture_rgb_mae_0_255"] = float(np.abs(rgb[indices].astype(np.int16)-actual).mean())
            rgb[indices] = actual
            context["synchronized_reference_frame"] = int(captured["frame"])
            reference = captured["depth"][:, ::DEPTH_STRIDE, ::DEPTH_STRIDE].astype(np.float32)/100
    estimate = DenseReconstructor(args.checkpoint).reconstruct(rgb).depth_m.numpy()[indices]
    locations, texture = surface_points(rgb[indices], estimate, names)
    view = ((-2.8, -1.2, 2.75), (13., 0., 0.9))
    panels = [("Front camera RGB", rgb[CAMERA_NAMES.index("front_main")]),
              ("3D with camera colors and learned depth", render(locations, texture, *view))]
    if reference is not None:
        reference_points, reference_colors = surface_points(rgb[indices], reference, names)
        valid = (reference >= 0.25) & (reference < MAX_DEPTH_METERS-0.1)
        delta = np.abs(reference-estimate)[valid]
        context.update(reference_only_for_evaluation="CARLA depth cameras", absolute_depth_error_median_m=float(np.median(delta)),
                       depth_within_1m_fraction=float((delta <= 1.).mean()))
        panels.append(("3D with simulator depth for comparison", render(reference_points, reference_colors, *view)))
    args.output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.3*len(panels), 3.6), facecolor="#131a22", layout="constrained")
    for axis, (label, image) in zip(axes, panels, strict=True):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(label, color="white", loc="left", fontsize=12)
        axis.set_axis_off()
    fig.savefig(args.output/"rgb-surface-comparison.png", dpi=115, facecolor=fig.get_facecolor())
    context["textured_3d_points"] = export_ply(args.output/"rgb-colored-reconstruction.ply", locations, texture)
    if reference is not None:
        context["simulator_reference_points"] = export_ply(args.output/"simulator-rgbd-reference.ply", reference_points, reference_colors)
    write_json(args.output/"report.json", context)
    print(context, flush=True)


if __name__ == "__main__":
    main()
