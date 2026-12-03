"""Match a synchronized camera rig across a set of metric depths for offline reconstruction."""

from math import cos, radians, sin, tan

import cv2
import numpy as np

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.surround import MOUNTS


def camera_axes(mount, width):
    pitch, yaw = radians(mount.pitch), radians(mount.yaw)
    axes = np.array([[cos(pitch) * cos(yaw), cos(pitch) * sin(yaw), sin(pitch)],
                     [-sin(yaw), cos(yaw), 0],
                     [-sin(pitch) * cos(yaw), -sin(pitch) * sin(yaw), cos(pitch)]], dtype=np.float32)
    return axes, width / (2 * tan(radians(mount.fov) / 2))


def image_coordinates(camera_space, focal, width, height):
    distance, horizontal, vertical = np.moveaxis(camera_space, -1, 0)
    scale = focal / np.maximum(distance, 0.05)
    x = width / 2 - 0.5 + scale * horizontal
    y = height / 2 - 0.5 - scale * vertical
    visible = (distance > 0.05) & (x >= 1) & (x < width - 2) & (y >= 1) & (y < height - 2)
    return x, y, distance, visible


def photometric_features(rgb):
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]).astype(np.float32) / 255
    average = np.stack([cv2.blur(frame, (7, 7)) for frame in gray])
    squared = np.stack([cv2.blur(frame**2, (7, 7)) for frame in gray])
    texture = np.sqrt(np.maximum(0, squared - average**2))
    return gray, (gray - average) / (texture + 0.03), texture


def patch_cost(frame, detail, target_frame, target_detail, x, y, visible):
    other_frame = cv2.remap(target_frame, x, y, cv2.INTER_LINEAR)
    other_detail = cv2.remap(target_detail, x, y, cv2.INTER_LINEAR)
    error = (0.52 * np.minimum(np.abs(other_detail - detail), 1.5) +
             2 * np.minimum(np.abs(other_frame - frame), 0.3))
    return cv2.blur(np.where(visible, error, 1.5), (5, 5))


def matching_depths(rgb, origins, rays, selected):
    """Return depth and reliability for the requested cameras using the entire RGB rig."""
    height, width = rgb.shape[1:3]
    origins = origins.reshape(-1, 3)
    cameras = [camera_axes(mount, width) for mount in MOUNTS]
    gray, detail, texture = photometric_features(rgb)
    inverse = np.linspace(1 / MAX_DEPTH_METERS, 1 / 2, 160, dtype=np.float32)
    depths, costs, margins = [], [], []
    for source, frame in enumerate(gray):
        volume = np.full((len(inverse), height, width), 2, dtype=np.float32)
        for target, (rotation, focal) in enumerate(cameras):
            baseline = origins[source] - origins[target]
            yaw = (MOUNTS[source].yaw - MOUNTS[target].yaw + 180) % 360 - 180
            if np.linalg.norm(baseline) < 0.18 or abs(yaw) > 115:
                continue
            offset = baseline @ rotation.T
            directions = rays[source] @ rotation.T
            for index, inverse_depth in enumerate(inverse):
                coords = directions + offset * inverse_depth
                x, y, _, visible = image_coordinates(coords, focal, width, height)
                if not visible.any():
                    continue
                error = patch_cost(frame, detail[source], gray[target], detail[target], x, y, visible)
                np.minimum(volume[index], np.where(visible, error, 2), out=volume[index])
        best = inverse[volume.argmin(0)]
        cost = volume.min(0)
        alternatives = np.abs(inverse[:, None, None] - best) > np.maximum(0.018, 0.14 * best)
        margin = np.where(alternatives, volume, 2).min(0) - cost
        depths.append(1 / best)
        costs.append(cost)
        margins.append(margin)

    depths = np.asarray(depths)
    masks = []
    for source in selected:
        points = origins[source] + rays[source] * depths[source, ..., None]
        consistent = np.zeros((height, width), dtype=bool)
        for target, (rotation, focal) in enumerate(cameras):
            if np.linalg.norm(origins[source] - origins[target]) < 0.18:
                continue
            coords = (points - origins[target]) @ rotation.T
            x, y, distance, visible = image_coordinates(coords, focal, width, height)
            returned = cv2.remap(depths[target], x, y, cv2.INTER_NEAREST)
            consistent |= visible & (np.abs(returned - distance) < 0.20 * distance)
        masks.append(consistent & (costs[source] < 0.35) & (margins[source] > 0.025) & (texture[source] > 0.02))
    return depths[selected], np.asarray(masks)


def propagate_matches(rgb, depth, accepted):
    """Fill gaps from agreeing stereo matches on the same side of an image edge."""
    radius = max(4, round(rgb.shape[2] / 40))
    offsets = sorted({0, -2, 2, *(sign * step for step in (radius // 4, radius // 2, radius)
                                 for sign in (-1, 1))})
    propagated, supported = [], []
    for color, anchor, known in zip(rgb, depth, accepted, strict=True):
        color = color.astype(np.float32) / 255
        height, width = anchor.shape
        border = np.pad(color, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
        inverse = 1 / np.pad(anchor.clip(0.25).astype(np.float32), radius, mode="edge")
        trust = np.pad(known, radius)
        support = np.zeros_like(anchor)
        first = np.zeros_like(anchor)
        second = np.zeros_like(anchor)
        for dy in offsets:
            for dx in offsets:
                row, column = radius + dy, radius + dx
                neighbor = np.s_[row:row + height, column:column + width]
                middle_row, middle_col = radius + dy // 2, radius + dx // 2
                middle = np.s_[middle_row:middle_row + height, middle_col:middle_col + width]
                # Penalize paths across a color boundary as well as dissimilar endpoints.
                color_cost = np.square(border[neighbor] - color).mean(axis=-1)
                color_cost += 0.75 * np.square(border[middle] - color).mean(axis=-1)
                spatial_cost = (dy**2 + dx**2) / (0.8 * radius**2)
                weight = trust[neighbor] * np.exp(-color_cost / 0.085**2 - spatial_cost)
                values = inverse[neighbor]
                support += weight
                first += weight * values
                second += weight * values**2
        normalizer = support.clip(1e-8)
        mean = first / normalizer
        deviation = np.sqrt(np.maximum(0, second / normalizer - mean**2))
        estimate = 1 / mean.clip(1 / MAX_DEPTH_METERS)
        usable = ~known & (support > 0.65) & (deviation * estimate < 0.28)
        propagated.append(estimate)
        supported.append(usable)
    return np.asarray(propagated), np.asarray(supported)


def reprojection_gain(rgb, origins, rays, selected, before, proposal):
    """Photometric improvement in another camera using two competing depth hypotheses."""
    height, width = rgb.shape[1:3]
    origins = origins.reshape(-1, 3)
    cameras = [camera_axes(mount, width) for mount in MOUNTS]
    gray, detail, _ = photometric_features(rgb)
    gains = np.full_like(before, -1)
    for index, source in enumerate(selected):
        for target, (rotation, focal) in enumerate(cameras):
            baseline = origins[source] - origins[target]
            if np.linalg.norm(baseline) < 0.18:
                continue
            offset = baseline @ rotation.T
            direction = rays[source] @ rotation.T
            first = direction + offset / before[index, ..., None]
            second = direction + offset / proposal[index, ..., None]
            px, py, _, visible_first = image_coordinates(first, focal, width, height)
            qx, qy, _, visible_second = image_coordinates(second, focal, width, height)
            shared = visible_first & visible_second
            if not shared.any():
                continue
            same_patch = (gray[source], detail[source], gray[target], detail[target])
            old_cost = patch_cost(*same_patch, px, py, shared)
            new_cost = patch_cost(*same_patch, qx, qy, shared)
            moved = np.hypot(px - qx, py - qy) >= 0.35
            np.maximum(gains[index], np.where(shared & moved, old_cost - new_cost, -1), out=gains[index])
    return gains


def reprojection_color_error(rgb, origins, rays, selected, depth):
    """Compare each projected surface color against the RGB from overlapping views."""
    height, width = rgb.shape[1:3]
    origins = origins.reshape(-1, 3)
    cameras = [camera_axes(mount, width) for mount in MOUNTS]
    images = [cv2.GaussianBlur(frame.astype(np.float32) / 255, (3, 3), 0.7) for frame in rgb]
    error = np.full_like(depth, np.inf)
    for index, source in enumerate(selected):
        points = origins[source] + rays[source] * depth[index, ..., None]
        for target, (rotation, focal) in enumerate(cameras):
            if np.linalg.norm(origins[source] - origins[target]) < 0.18:
                continue
            x, y, _, visible = image_coordinates((points - origins[target]) @ rotation.T, focal, width, height)
            if not visible.any():
                continue
            color = cv2.remap(images[target], x, y, cv2.INTER_LINEAR)
            delta = np.abs(color - images[source]).mean(axis=-1)
            np.minimum(error[index], np.where(visible, delta, np.inf), out=error[index])
    return error
