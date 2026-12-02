from itertools import product

import numpy as np
from PIL import Image, ImageDraw

from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE


PANEL_SIZE = (272, 288)
BACKGROUND = (19, 25, 33)
HEIGHT_COLORS = np.array([
    (45, 115, 125), (63, 145, 159), (68, 176, 176), (92, 195, 173), (142, 207, 128),
    (188, 212, 109), (226, 209, 104), (235, 180, 90), (239, 145, 79), (238, 103, 73),
], dtype=np.uint8)
SEMANTIC_COLORS = np.array([
    (109, 120, 129), (59, 112, 156), (234, 240, 246), (255, 205, 48),
    (78, 214, 242), (237, 123, 206), (254, 110, 82),
], dtype=np.uint8)
SEMANTIC_NAMES = ("Road", "Lane line", "Centerline", "Vehicle", "Pedestrian", "Obstacle")


def _draw_semantic_legend(draw):
    for index, name in enumerate(SEMANTIC_NAMES):
        x, y = 12 + (index % 3) * 85, 259 + (index // 3) * 13
        draw.rectangle((x, y + 2, x + 7, y + 9), fill=tuple(SEMANTIC_COLORS[index + 1]))
        draw.text((x + 10, y), name, fill="white")


def overhead_view(volume, semantics=None):
    heights = np.where(volume == 1, np.arange(GRID_SHAPE[0])[:, None, None], -1).max(axis=0)
    ground = np.full((*heights.shape, 3), BACKGROUND, dtype=np.uint8)
    ground[(volume == -1).any(axis=0)] = (48, 58, 70)
    ground[heights >= 0] = HEIGHT_COLORS[heights[heights >= 0]]
    if semantics is not None:
        evidence = semantics.max(axis=1)
        for label in (0, 1, 2, 3, 6, 4, 5):
            ground[evidence[label] >= 64] = SEMANTIC_COLORS[label]
    scale = 3
    height, width = np.array(heights.shape) * scale
    panel = Image.new("RGB", PANEL_SIZE, BACKGROUND)
    left, top = (PANEL_SIZE[0] - width) // 2, 33
    panel.paste(Image.fromarray(ground[::-1].copy()).resize((width, height), Image.Resampling.NEAREST), (left, top))
    draw = ImageDraw.Draw(panel)
    x = left + int(-GRID_ORIGIN[1] / VOXEL_EDGE[1] * scale)
    y = top + height - int(-GRID_ORIGIN[0] / VOXEL_EDGE[0] * scale)
    draw.polygon(((x, y - 8), (x - 5, y + 5), (x + 5, y + 5)), fill="white")
    draw.text((12, 9), "Reconstructed 3D / overhead", fill="white")
    if semantics is None:
        draw.text((12, 263), "Surface height", fill="white")
        for index, color in enumerate(HEIGHT_COLORS):
            draw.rectangle((106 + 12 * index, 264, 116 + 12 * index, 272), fill=tuple(color))
    else:
        _draw_semantic_legend(draw)
    return panel


CAMERA_POSITION = np.array((-10.5, 0.0, 6.5))
CAMERA_FORWARD = np.array((8.0, 0.0, 0.0)) - CAMERA_POSITION
CAMERA_FORWARD /= np.linalg.norm(CAMERA_FORWARD)
CAMERA_RIGHT = np.array((0.0, 1.0, 0.0))
CAMERA_UP = np.cross(CAMERA_FORWARD, CAMERA_RIGHT)
EGO_CORNERS = np.array(list(product((-2.4, 2.4), (-0.93, 0.93), (0.0, 1.45))))


def _project_positions(positions):
    relative = positions - CAMERA_POSITION
    depth = (relative * CAMERA_FORWARD).sum(axis=-1)
    focal = 137 / np.maximum(depth, 0.05)
    x = PANEL_SIZE[0] / 2 + (relative * CAMERA_RIGHT).sum(axis=-1) * focal
    y = 125 - (relative * CAMERA_UP).sum(axis=-1) * focal
    return np.stack((x, y), axis=-1), depth


def third_person_view(volume, semantics=None):
    cells = np.argwhere(volume == 1)
    positions = (cells[:, [1, 2, 0]] + 0.5) * VOXEL_EDGE + GRID_ORIGIN
    screen, depth = _project_positions(positions)
    valid = (depth > 0.5) & (screen[:, 0] >= 0) & (screen[:, 0] < PANEL_SIZE[0])
    valid &= (screen[:, 1] > 27) & (screen[:, 1] < 253)
    indices = np.flatnonzero(valid)
    far_to_near = indices[np.argsort(depth[indices])[::-1]]
    panel = Image.new("RGB", PANEL_SIZE, BACKGROUND)
    draw = ImageDraw.Draw(panel)
    colors = HEIGHT_COLORS[cells[:, 0]]
    if semantics is not None:
        likelihood = semantics[:, cells[:, 0], cells[:, 1], cells[:, 2]]
        colors = SEMANTIC_COLORS[likelihood.argmax(axis=0)]
    for index in far_to_near:
        x, y = screen[index]
        radius = min(5, max(1, round(28 / depth[index])))
        draw.rectangle((x - radius, y - radius, x + radius, y + radius),
                       fill=tuple(colors[index]))
    ego, _ = _project_positions(EGO_CORNERS)
    for index, corner in enumerate(ego):
        for axis in (1, 2, 4):
            adjacent = index ^ axis
            if index < adjacent:
                draw.line((tuple(corner), tuple(ego[adjacent])), fill="white", width=1)
    draw.text((12, 9), "Reconstructed 3D / third person", fill="white")
    if semantics is None:
        draw.text((12, 263), "White outline: ego vehicle", fill="white")
    else:
        _draw_semantic_legend(draw)
    return panel
