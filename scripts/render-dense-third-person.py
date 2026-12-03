"""Reconstruct a recorded RGB scene at native pixel spacing and render equal-view comparisons."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import torch
from torch.nn import functional as F

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.reconstruction_stereo import matching_depths, propagate_matches, reprojection_color_error, reprojection_gain
from avlab.semantic_world import SemanticDriver
from avlab.surround import CAMERA_NAMES, vehicle_rays


MIN_DEPTH = 0.25
MAX_VALID_DEPTH = MAX_DEPTH_METERS - 0.1
MIN_STEREO_COVERAGE = 0.05
MIN_REPROJECTION_GAIN = 0.016
MAX_REPROJECTED_COLOR_ERROR = 0.14
BACKGROUND = (18, 25, 33)
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
VIEW = ((-6.8, -4.0, 4.9), (14.0, 0.0, 1.0))


@torch.inference_mode()
def native_depth(driver, rgb, origins, rays):
    """Run the existing stride-two network on all four pixel offsets."""
    scene = driver.scene
    images = torch.as_tensor(rgb).unsqueeze(0)
    height, width = rgb.shape[1:3]
    rows, columns = torch.arange(height), torch.arange(width)
    result = torch.empty(rgb.shape[:-1])
    state = scene.depth.origins, scene.depth.rays, scene.depth.ground_log
    try:
        scene.depth.origins = origins
        for dy in range(DEPTH_STRIDE):
            for dx in range(DEPTH_STRIDE):
                # Keep the complete image dimensions for the pedestrian RGB branch.
                shifted = images[:, :, (rows + dy).clamp_max(height - 1)]
                shifted = shifted[:, :, :, (columns + dx).clamp_max(width - 1)]
                phase_rays = rays[:, dy::DEPTH_STRIDE, dx::DEPTH_STRIDE]
                scene.depth.rays = phase_rays
                ground = origins[..., 2] / (-phase_rays[..., 2]).clamp_min(0.01)
                scene.depth.ground_log = ground.clamp(MIN_DEPTH, MAX_DEPTH_METERS).log()
                result[:, dy::DEPTH_STRIDE, dx::DEPTH_STRIDE] = scene.surfaces(shifted)[0][0]
    finally:
        scene.depth.origins, scene.depth.rays, scene.depth.ground_log = state
    return result


def native_features(rgb, depth, origins, rays):
    ground = origins[..., 2] / (-rays[..., 2]).clamp_min(0.01)
    return torch.cat((depth.log().unsqueeze(-1),
                      ground.clamp(MIN_DEPTH, MAX_DEPTH_METERS).log().unsqueeze(-1),
                      rays, torch.from_numpy(rgb).float() / 255), dim=-1)


def calibrated_depth(features, expected, fit):
    """Reuse the Town01 calibration with one whole camera held out per prediction."""
    sampled = slice(None, None, DEPTH_STRIDE)
    desired = expected[:, sampled, sampled]
    training = features[:, sampled, sampled]
    valid = (desired >= MIN_DEPTH) & (desired < MAX_VALID_DEPTH)
    corrected = []
    for held_out in range(len(features)):
        use = (torch.arange(len(features)) != held_out)[:, None, None] & valid
        predict = fit(training[use], desired[use].log(), desired[use], True, True, 7653 + held_out)
        with torch.no_grad():
            values = features[held_out]
            depth = predict(values.flatten(0, 1)).reshape(values.shape[:2]).exp()
        corrected.append(depth.clamp(MIN_DEPTH, MAX_DEPTH_METERS))
    return torch.stack(corrected)


def score(depth, reference, available=None):
    valid = torch.isfinite(reference) & (reference >= MIN_DEPTH) & (reference < MAX_VALID_DEPTH)
    available = torch.ones_like(valid) if available is None else available
    error = (depth - reference).abs()
    metrics = {}
    for low, high in ((0, 60), (0, 20), (20, 35), (35, 60)):
        in_range = valid & (reference >= low) & (reference < high)
        selected = error[in_range & available]
        if selected.numel():
            metrics[f"{low}-{high}m"] = {
                "pixels": selected.numel(),
                "eligible_pixels": int(in_range.sum()),
                "median_absolute_m": float(selected.median()),
                "within_1m_fraction": float((selected <= 1).float().mean()),
            }
    return metrics


def depth_discontinuities(depth, valid):
    """Locate surface jumps between neighboring samples in the camera image."""
    edges = np.zeros_like(valid)
    for axis in (1, 2):
        adjacent = [slice(None)] * depth.ndim
        opposite = adjacent.copy()
        adjacent[axis] = slice(1, None)
        opposite[axis] = slice(None, -1)
        adjacent, opposite = tuple(adjacent), tuple(opposite)
        left, right = depth[adjacent], depth[opposite]
        jump = np.abs(left - right) > np.maximum(0.4, 0.12 * np.minimum(left, right))
        jump &= valid[adjacent] & valid[opposite]
        edges[adjacent] |= jump
        edges[opposite] |= jump
    return edges


def score_edges(depth, reference):
    expected, predicted = reference.numpy(), depth.numpy()
    valid = np.isfinite(expected) & (expected >= MIN_DEPTH) & (expected < 30)
    actual_edges = depth_discontinuities(expected, valid)
    predicted_edges = depth_discontinuities(predicted, valid)
    kernel = np.ones((3, 3), dtype=np.uint8)
    near_actual = np.stack([cv2.dilate(frame.astype(np.uint8), kernel) > 0 for frame in actual_edges])
    near_predicted = np.stack([cv2.dilate(frame.astype(np.uint8), kernel) > 0 for frame in predicted_edges])
    measured = near_actual & valid
    if not measured.any():
        return {}
    return {"edge_region_pixels": int(measured.sum()),
            "edge_median_absolute_m": float(np.median(np.abs(expected - predicted)[measured])),
            "edge_precision_within_1px": int((predicted_edges & near_actual).sum()) / max(1, int(predicted_edges.sum())),
            "edge_recall_within_1px": int((actual_edges & near_predicted).sum()) / int(actual_edges.sum())}


def complete_depth(rgb, origins, rays, selected, predicted, corrected, matched_depth, accepted):
    accepted = accepted & (matched_depth < MAX_VALID_DEPTH)
    previous = torch.where(accepted, matched_depth, corrected)
    previous_available = accepted | (predicted < MAX_VALID_DEPTH)
    # A sparse set of matches cannot support spreading estimates into unobserved geometry.
    if accepted.float().mean() < MIN_STEREO_COVERAGE:
        return previous, previous, previous_available, torch.zeros_like(accepted)

    proposed_depth, support = propagate_matches(rgb[selected], matched_depth.numpy(), accepted.numpy())
    gain = reprojection_gain(rgb, origins, rays, selected, previous.numpy(), proposed_depth)
    support = torch.from_numpy(support & (gain > MIN_REPROJECTION_GAIN))
    improved = torch.where(support, torch.from_numpy(proposed_depth), previous)
    # A range-capped monocular ray has no supported surface unless matches confirm it.
    available = previous_available | support
    # Where a second view is available, reject unsupported color outliers from the 3D file.
    color_error = reprojection_color_error(rgb, origins, rays, selected, improved.numpy())
    available &= accepted | torch.from_numpy(~np.isfinite(color_error) | (color_error <= MAX_REPROJECTED_COLOR_ERROR))
    return previous, improved, available, support


def surface(rgb, depth, origins, rays):
    points = origins + rays * depth.unsqueeze(-1)
    x, y, z = points.unbind(-1)
    valid = torch.isfinite(depth) & (depth >= MIN_DEPTH) & (depth < MAX_VALID_DEPTH)
    valid &= (x > 0.8) & (x < MAX_DEPTH_METERS) & (y.abs() < 16) & (z > -0.8) & (z < 12)
    return points[valid].numpy(), rgb[valid.numpy()]


def read_ply(path):
    with path.open("rb") as stream:
        header = []
        for line in stream:
            header.append(line)
            if line.strip() == b"end_header":
                break
        count = next(int(line.split()[-1]) for line in header if line.startswith(b"element vertex "))
        vertices = np.fromfile(stream, dtype=vertex_dtype(), count=count)
    return (np.column_stack([vertices[name] for name in ("x", "y", "z")]),
            np.column_stack([vertices[name] for name in ("red", "green", "blue")]))


def vertex_dtype():
    return [(axis, "<f4") for axis in ("x", "y", "z")] + [
        (channel, "u1") for channel in ("red", "green", "blue")
    ]


def write_ply(path, cloud):
    points, colors = cloud
    vertices = np.empty(len(points), dtype=vertex_dtype())
    for axis, values in zip(("x", "y", "z"), points.T, strict=True):
        vertices[axis] = values
    for channel, values in zip(("red", "green", "blue"), colors.T, strict=True):
        vertices[channel] = values
    with path.open("xb") as stream:
        stream.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
                     "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                     "property uchar green\nproperty uchar blue\nend_header\n".encode("ascii"))
        vertices.tofile(stream)


def render(cloud, width=620, height=410, *, view=VIEW):
    points, color = cloud
    eye, target = np.asarray(view, dtype=np.float64)
    forward = target - eye
    distance = np.linalg.norm(forward)
    if not np.isfinite(distance) or distance == 0.:
        raise ValueError("The view needs two distinct, finite camera points.")
    forward /= distance
    right = np.cross((0, 0, 1), forward)
    right_length = np.linalg.norm(right)
    right = right / right_length if right_length > 1e-8 else np.array([0., 1., 0.])
    up = np.cross(forward, right)
    focal = width / (2 * np.tan(np.deg2rad(65 / 2)))
    relative = points - eye
    depth = relative @ forward
    near = depth > 0.25
    relative, depth, color = relative[near], depth[near], color[near]
    u = np.rint(width / 2 + focal * (relative @ right) / depth).astype(np.int32)
    v = np.rint(height / 2 - focal * (relative @ up) / depth).astype(np.int32)
    pixels, distances, sources = [], [], []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dx * dx + dy * dy > 9:
                continue
            x, y = u + dx, v + dy
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            pixels.append(y[inside] * width + x[inside])
            distances.append(depth[inside] + 0.005 * (dx * dx + dy * dy))
            sources.append(np.flatnonzero(inside))
    pixel, source = np.concatenate(pixels), np.concatenate(sources)
    order = np.lexsort((np.concatenate(distances), pixel))
    destinations = pixel[order]
    first = (order[np.r_[True, destinations[1:] != destinations[:-1]]]
             if order.size else order)
    image = np.full((width * height, 3), BACKGROUND, dtype=np.uint8)
    image[pixel[first]] = color[source[first]]
    return Image.fromarray(image.reshape(height, width, 3)), len(first) / len(image)


def panel(path, cloud, before, reference):
    canvas = Image.new("RGB", (1908, 535), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT_PATH, 29)
    label = ImageFont.truetype(FONT_PATH, 20)
    note = ImageFont.truetype(FONT_PATH, 16)
    draw.text((16, 11), "Town01 · 카메라로 재구성한 3D 공간 · 차량 뒤 왼편", font=title, fill="white")
    farthest = cloud[0][:, 0].max(initial=0)
    old_range = before[0][:, 0].max(initial=0)
    names = (f"직전 RGB 재구성 (전방 {old_range:.0f}m)", f"개선 RGB 재구성 (전방 {farthest:.0f}m)",
             "RGB-D 기준 (동일 범위·원본 픽셀)")
    coverage = {}
    for index, (name, data) in enumerate(zip(names, (before, cloud, reference), strict=True)):
        x = 16 + index * 632
        draw.text((x, 61), name, font=label, fill="white")
        view, filled = render(data)
        canvas.paste(view, (x, 93))
        coverage[("previous", "improved", "reference")[index]] = filled
    draw.text((16, 507), "같은 시점과 점 크기로 비교. 어두운 부분은 이 시점에서 표시할 표면이 없는 영역.",
              font=note, fill=(176, 192, 204))
    canvas.save(path, quality=91, optimize=True)
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "reference", "checkpoint", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with np.load(args.capture, allow_pickle=False) as original:
        if tuple(original["names"]) != CAMERA_NAMES:
            raise ValueError("The capture must contain the calibrated eight-camera rig.")
        rgb = original["dense"]
    with np.load(args.reference, allow_pickle=False) as reference:
        names = tuple(reference["names"])
        official = torch.from_numpy(reference["depth"].astype(np.float32) / 100)
        matching_rgb = reference["dense"]
    selected = [CAMERA_NAMES.index(name) for name in names]
    if not np.array_equal(rgb[selected], matching_rgb) or official.shape != matching_rgb.shape[:-1]:
        raise ValueError("Camera RGB and reference depths must come from synchronized views.")
    rig_origins, rig_rays = vehicle_rays(stride=1, image_shape=rgb.shape[1:])
    driver = SemanticDriver(args.checkpoint, "cpu")
    predicted = native_depth(driver, rgb, rig_origins, rig_rays)[selected]
    origins, rays = rig_origins[selected], rig_rays[selected]
    fit = runpy.run_path(str(Path(__file__).with_name("calibrate-depth-views.py")))["fit"]
    corrected = calibrated_depth(native_features(matching_rgb, predicted, origins, rays), official, fit)
    # Native predictions at the original pixel offsets match the previous reconstruction.
    low_resolution = corrected[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE]
    interpolated = F.interpolate(low_resolution[:, None].reciprocal(), size=official.shape[-2:],
                                 mode="bilinear", align_corners=False)[:, 0].reciprocal()
    filtered = {
        "native_unmodified": predicted,
        "native_calibrated": corrected,
        "interpolated_calibration": interpolated,
    }
    metrics = {name: score(depth, official) for name, depth in filtered.items()}
    matched_depth, accepted = matching_depths(rgb, rig_origins.numpy(), rig_rays.numpy(), selected)
    matched_depth, accepted = torch.from_numpy(matched_depth), torch.from_numpy(accepted)
    previous_depth, improved, available, propagated = complete_depth(
        rgb, rig_origins.numpy(), rig_rays.numpy(), selected, predicted, corrected, matched_depth, accepted
    )
    metrics["previous_fusion"] = score(previous_depth, official)
    metrics["improved_fusion"] = score(improved, official)
    metrics["improved_rendered"] = score(improved, official, available)
    edges = {name: score_edges(depth, official)
             for name, depth in (("previous_fusion", previous_depth), ("improved_fusion", improved))}
    cloud = surface(matching_rgb, improved.masked_fill(~available, MAX_DEPTH_METERS), origins, rays)
    previous = read_ply(args.previous)
    benchmark = surface(matching_rgb, official, origins, rays)
    args.output.mkdir(parents=True, exist_ok=False)
    coverage = panel(args.output / "comparison.jpg", cloud, previous, benchmark)
    write_ply(args.output / "reconstruction.ply", cloud)
    populations = {
        name: {"points": len(points), "beyond_31m": int((points[:, 0] >= 31).sum()),
               "beyond_40m": int((points[:, 0] >= 40).sum()), "max_forward_m": float(points[:, 0].max())}
        for name, (points, _) in (("previous", previous), ("improved", cloud), ("reference", benchmark))
    }
    report = {"scene_scope": "Town01 single synchronized frame, with one camera held out per calibration",
              "cameras": list(names), "native_width_height": list(rgb.shape[2:0:-1]),
              "points": populations, "display_pixel_coverage": coverage, "depth_errors": metrics,
              "depth_edges": edges, "propagated_pixels": int(propagated.sum()),
              "stereo_support_fraction": float((accepted & (matched_depth < MAX_VALID_DEPTH)).float().mean())}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
