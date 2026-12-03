"""Export finer camera-only 3D reconstruction and a matched visual comparison."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.dense_reconstruction import DenseReconstructor
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES
from avlab.surround import CAMERA_NAMES, vehicle_rays
from avlab.world_view import SEMANTIC_COLORS


def points(scene):
    geometry = scene.geometry.numpy()
    semantic = scene.semantics.numpy()
    painted = semantic[2:4].max(axis=0) >= 64
    cells = np.argwhere((geometry > 0) | painted)
    if not len(cells):
        return np.empty((0, 3)), np.empty(0, dtype=np.uint8)
    xyz = (cells[:, [1, 2, 0]]+0.5)*scene.grid.edge + scene.grid.origin
    scores = semantic[:, cells[:, 0], cells[:, 1], cells[:, 2]]
    labels = scores.argmax(axis=0).astype(np.uint8)
    return xyz, labels


def ply(path, xyz, labels):
    layout = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("class_id", "u1")]
    data = np.empty(len(xyz), dtype=layout)
    for axis, column in zip(("x", "y", "z"), xyz.T, strict=True):
        data[axis] = column
    for channel, values in zip(("red", "green", "blue"), SEMANTIC_COLORS[labels].T, strict=True):
        data[channel] = values
    data["class_id"] = labels
    with path.open("xb") as file:
        file.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                   "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                   "property uchar green\nproperty uchar blue\nproperty uchar class_id\nend_header\n".encode("ascii"))
        data.tofile(file)


def render_comparison(image, captures, *, baseline_native=True):
    background = "#121922"
    fig = plt.figure(figsize=(13.8, 8.0), facecolor=background, layout="constrained")
    index = CAMERA_NAMES.index("front_main")
    for row, (rgb, scene) in enumerate(captures):
        xyz, labels = points(scene)
        local = (xyz[:, 0] >= -6.) & (xyz[:, 0] <= 28.) & (abs(xyz[:, 1]) <= 12.)
        xyz, labels = xyz[local], labels[local]
        palette = SEMANTIC_COLORS[labels] / 255
        stride = scene.grid.edge[0]
        camera = fig.add_subplot(2, 3, row*3+1)
        camera.imshow(rgb[index], interpolation="nearest")
        camera.set_axis_off()
        source = "native RGB" if row or baseline_native else "downsampled RGB"
        camera.set_title(f"{rgb.shape[2]} × {rgb.shape[1]} {source}", loc="left", color="white", fontsize=12)
        overhead = fig.add_subplot(2, 3, row*3+2, facecolor=background)
        overhead.scatter(xyz[:, 1], xyz[:, 0], color=palette, s=(10 * stride)**2, marker="s", linewidths=0)
        overhead.scatter(0, 0, color="white", s=34, marker="^")
        overhead.set(xlim=(-12, 12), ylim=(-6, 28), xlabel="Lateral (m)", ylabel="Forward (m)")
        overhead.set_aspect("equal")
        overhead.grid(alpha=0.17)
        overhead.set_title(f"Overhead  •  {stride:.3f} m planar cells", loc="left", color="white", fontsize=12)
        overhead.tick_params(colors="#adbbc9", labelsize=8)
        overhead.xaxis.label.set_color("#adbbc9")
        overhead.yaxis.label.set_color("#adbbc9")
        for border in overhead.spines.values():
            border.set_color("#344251")
        perspective = fig.add_subplot(2, 3, row*3+3, projection="3d", facecolor=background)
        perspective.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=palette, s=(7*stride)**2,
                            linewidths=0, depthshade=False)
        perspective.scatter(0, 0, 0.2, color="white", marker="^", s=16)
        perspective.set(xlim=(-6, 28), ylim=(-12, 12), zlim=(-1, 4))
        perspective.set_box_aspect((34, 24, 8))
        perspective.view_init(elev=28, azim=165)
        perspective.set_axis_off()
        perspective.set_title("Third-person 3D", loc="left", color="white", fontsize=12)
    legend = [Patch(color=tuple(rgb/255), label=name.replace("_", " ").title())
              for name, rgb in zip(CLASSES, SEMANTIC_COLORS, strict=True)]
    fig.legend(handles=legend, loc="outside lower center", ncols=7, facecolor=background, edgecolor="none",
               labelcolor="white", fontsize=9)
    fig.suptitle("Native camera resolution and reconstructed 3D", color="white", fontsize=17, weight="bold")
    fig.savefig(image, dpi=125, facecolor=background)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    source_group = cli.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--capture", type=Path, help="Synchronized paired capture from capture-camera-resolution.py.")
    source_group.add_argument("--recording", type=Path, help="Eight-view camera recording from an existing benchmark.")
    cli.add_argument("--tick", type=int, default=35, help="Frame tick when using --recording.")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--factor", type=int, choices=(2, 3), default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    with np.load(args.capture or args.recording, allow_pickle=False) as source:
        if args.capture:
            if tuple(source["names"]) != CAMERA_NAMES:
                raise ValueError("The captured views should match the checkpoint's camera rig in order.")
            standard, high = source["standard"], source["dense"]
            reference = source["depth"] if "depth" in source else None
            baseline_native = bool(source["native_standard"]) if "native_standard" in source else True
            frame = {"synchronized_carla_frame": int(source["frame"])}
            if "town" in source:
                frame["town"] = str(source["town"])
            staged_actors = source["staged_actors"].tolist() if "staged_actors" in source else []
        else:
            indices = np.flatnonzero(source["ticks"] == args.tick)
            if len(indices) != 1:
                raise ValueError(f"The recording must contain exactly one camera frame at control tick {args.tick}.")
            standard = high = source["rgb"][indices[0]]
            reference, baseline_native, frame, staged_actors = None, True, {"recorded_control_tick": args.tick}, []
    compare = DenseReconstructor(args.checkpoint)
    start = perf_counter()
    coarse = compare.reconstruct(standard, factor=1)
    standard_seconds = perf_counter()-start
    start = perf_counter()
    dense = compare.reconstruct(high, factor=args.factor)
    dense_seconds = perf_counter()-start
    predicted = dense.geometry > 0
    summary = {
        **frame, "cameras": list(CAMERA_NAMES), "staged_actors": staged_actors,
        "prediction_source": "native RGB only",
        "stock": {"rgb_width_height": [standard.shape[2], standard.shape[1]], "native_camera_capture": baseline_native,
                  "grid_shape_zxy": coarse.grid.shape,
                  "edge_xyz_m": coarse.grid.edge, "occupied_cells": int((coarse.geometry > 0).sum()),
                  "projection_rays_per_view": int(coarse.depth_m[0].numel()), "cpu_reconstruction_s": standard_seconds},
        "detail": {"rgb_width_height": [high.shape[2], high.shape[1]], "grid_shape_zxy": dense.grid.shape,
                   "edge_xyz_m": dense.grid.edge, "occupied_cells": int(predicted.sum()),
                   "projection_rays_per_view": int(dense.depth_m[0].numel()), "cpu_reconstruction_s": dense_seconds},
    }
    if reference is not None:
        origins, rays = vehicle_rays(image_shape=tuple(high.shape[1:]))
        depth_reference = torch.from_numpy(reference[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE].astype(np.float32)/100)
        valid = (depth_reference >= 0.25) & (depth_reference < MAX_DEPTH_METERS - 0.1)
        actual = dense.grid.geometry(origins, rays, depth_reference[None])[0] > 0
        summary["detail"].update(native_depth_median_absolute_error_m=float((dense.depth_m-depth_reference).abs()[valid].median()),
                                 native_depth_occupied_iou=float((predicted & actual).sum()/(predicted | actual).sum()))
    args.output.mkdir(exist_ok=False, parents=True)
    render_comparison(args.output/"camera-3d-resolution-comparison.png", ((standard, coarse), (high, dense)),
                      baseline_native=baseline_native)
    xyz, labels = points(dense)
    ply(args.output/"dense-reconstruction.ply", xyz, labels)
    np.savez_compressed(args.output/"dense-scene.npz", geometry=dense.geometry.numpy(), semantics=dense.semantics.numpy(),
                        origin_xyz_m=dense.grid.origin, voxel_edge_xyz_m=dense.grid.edge,
                        semantic_classes=np.asarray(CLASSES), camera_width_height=(high.shape[2], high.shape[1]))
    write_json(args.output/"report.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
