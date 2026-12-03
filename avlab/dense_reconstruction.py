"""Project native higher-resolution camera observations onto a finer metric 3D grid."""

from dataclasses import dataclass
from math import prod

import torch

from avlab.camera_rig import IMAGE_SHAPE, MAX_DEPTH_METERS
from avlab.semantic_labels import CENTERLINE, CLASSES, ROAD
from avlab.semantic_world import SemanticDriver
from avlab.surround import CAMERA_NAMES, GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE, vehicle_rays


@dataclass(frozen=True)
class VoxelGrid:
    """Coordinates use XYZ metres, while tensor axes are Z, X, Y."""

    shape: tuple[int, int, int]
    origin: tuple[float, float, float]
    edge: tuple[float, float, float]

    @classmethod
    def subdivide(cls, factor):
        if factor not in (1, 2, 3):
            raise ValueError("Choose voxel subdivision 1, 2, or 3.")
        return cls(tuple(size * factor for size in GRID_SHAPE), GRID_ORIGIN,
                   tuple(width / factor for width in VOXEL_EDGE))

    def indices(self, points, valid):
        x, y, z = ((points - points.new_tensor(self.origin)) / points.new_tensor(self.edge)).floor().long().unbind(-1)
        height, forward, lateral = self.shape
        valid = valid & (x >= 0) & (x < forward) & (y >= 0) & (y < lateral) & (z >= 0) & (z < height)
        position_x, position_y, position_z = points.unbind(-1)
        ego = (position_x.abs() < 2.45) & (position_y.abs() < 1.03) & (position_z > -0.1) & (position_z < 1.55)
        valid = valid & ~ego
        indices = ((z * forward + x) * lateral + y).masked_fill(~valid, 0).flatten(1)
        return indices, valid.flatten(1)

    def scatter(self, indices, weights):
        output = weights.new_zeros((indices.shape[0], prod(self.shape)))
        return output.scatter_reduce_(1, indices, weights, reduce="amax", include_self=True).unflatten(1, self.shape)

    def geometry(self, origins, rays, depth):
        delta = rays * depth.unsqueeze(-1)
        valid = depth >= 0.25
        indices, observed = self.indices(origins + delta, valid & (depth < MAX_DEPTH_METERS - 0.1))
        occupied = self.scatter(indices, observed.to(torch.uint8)).bool()
        indices, observed = self.indices(origins + delta / 3, valid)
        free = self.scatter(indices, observed.to(torch.uint8)).bool()
        indices, observed = self.indices(origins + delta * (2 / 3), valid)
        free |= self.scatter(indices, observed.to(torch.uint8)).bool()
        return occupied.to(torch.int8) - (free & ~occupied).to(torch.int8)

    def semantic_volume(self, origins, rays, depth, confidence, labels):
        points = origins + rays * depth.unsqueeze(-1)
        indices, valid = self.indices(points, (depth >= 0.25) & (depth < MAX_DEPTH_METERS - 0.1))
        volume = prod(self.shape)
        channels = confidence.new_zeros((indices.shape[0], volume * len(CLASSES)), dtype=torch.uint8)
        weights = confidence.mul(255).round().to(torch.uint8).flatten(1) * valid
        return channels.scatter_reduce_(1, indices + volume * labels.flatten(1), weights,
                                        reduce="amax", include_self=True).view(-1, len(CLASSES), *self.shape)


@dataclass(frozen=True)
class DenseScene:
    grid: VoxelGrid
    geometry: torch.Tensor
    semantics: torch.Tensor
    depth_m: torch.Tensor


class DenseReconstructor:
    """Run the existing camera networks on a separate, finer reconstruction path."""

    def __init__(self, checkpoint, device="cpu"):
        self.driver = SemanticDriver(checkpoint, device)

    def _paint(self, images, grid):
        centerline = self.driver.scene.centerlines
        if centerline is None or not bool(centerline.views.any()):
            return None
        frames = images[:, centerline.views]
        confidences = centerline(frames.flatten(0, 1)).softmax(1)[:, 2].unflatten(0, frames.shape[:2])
        origins, rays = vehicle_rays(1, image_shape=tuple(images.shape[-3:]))
        origins, rays = origins.to(images.device)[centerline.views], rays.to(images.device)[centerline.views]
        distance = (origins[..., 2] / (-rays[..., 2]).clamp_min(0.01)).expand_as(confidences)
        selected = (distance >= 0.25) & (distance < MAX_DEPTH_METERS - 0.1) & (confidences >= centerline.confidence)
        index, valid = grid.indices(origins + rays * distance.unsqueeze(-1), selected)
        return grid.scatter(index, confidences.mul(255).round().to(torch.uint8).flatten(1) * valid)

    def _ground(self, grid, origins, rays, scores, depth):
        indices, valid = grid.indices(origins + rays * depth.unsqueeze(-1), (depth >= 0.25) & (depth < MAX_DEPTH_METERS - 0.1))
        confidence = scores[:, :, ROAD:CENTERLINE+1].transpose(1, 2).flatten(2).mul(255).round().to(torch.uint8)
        return torch.stack([grid.scatter(indices, layer * valid) for layer in confidence.unbind(1)], dim=1)

    @torch.inference_mode()
    def reconstruct(self, rgb, *, factor=2):
        images = torch.as_tensor(rgb, device=self.driver.device)
        if images.ndim != 4 or len(images) != len(CAMERA_NAMES) or images.shape[-1] != 3 or images.dtype != torch.uint8:
            raise ValueError("Supply the calibrated eight-view RGB rig as uint8 camera, height, width, RGB.")
        height, width, _ = images.shape[1:]
        base_height, base_width, _ = IMAGE_SHAPE
        input_scale = height // base_height
        if input_scale not in (1, 2, 3) or (height, width) != (input_scale*base_height, input_scale*base_width):
            raise ValueError("Use a native 1x, 2x, or 3x camera resolution with the calibrated aspect ratio.")
        images = images.unsqueeze(0)
        grid = VoxelGrid.subdivide(factor)
        scene = self.driver.scene
        origins, rays = vehicle_rays(image_shape=(height, width, 3))
        origins, rays = origins.to(images.device), rays.to(images.device)
        scene.depth.origins, scene.depth.rays = origins, rays
        road_depth = (origins[..., 2] / (-rays[..., 2]).clamp_min(0.01)).clamp(0.25, MAX_DEPTH_METERS)
        scene.depth.ground_log = road_depth.log()
        depth, probabilities = scene.surfaces(images)
        geometry = grid.geometry(origins, rays, depth)
        confidence, labels = probabilities.max(2)
        semantics = grid.semantic_volume(origins, rays, depth, confidence, labels)
        if self.driver.voxel_ground_projection:
            semantics[:, ROAD:CENTERLINE+1] = self._ground(grid, origins, rays, probabilities, road_depth.expand_as(depth))
        paint = self._paint(images, grid)
        if paint is not None:
            semantics[:, CENTERLINE] = torch.maximum(semantics[:, CENTERLINE], paint)
        if scene.foreground is not None or scene.obstacles is not None:
            features = scene.foreground_inputs(images, depth, probabilities)
            for calibration in (scene.foreground, scene.obstacles):
                if calibration is None:
                    continue
                logits, distance = calibration(features, probabilities.movedim(2, -1), depth)
                confidence, classes = logits.softmax(-1).max(-1)
                projected = grid.semantic_volume(origins, rays, distance, confidence, classes)
                selected = calibration.classes()
                semantics[:, selected] = torch.maximum(semantics[:, selected], projected[:, selected])
        return DenseScene(grid, geometry[0].cpu(), semantics[0].cpu(), depth[0].cpu())
