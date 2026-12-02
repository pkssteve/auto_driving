"""Project learned vehicle and obstacle evidence with calibrated class and distance estimates."""

import torch
from torch import nn
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.semantic_labels import OBSTACLE, VEHICLE


FOREGROUND_SURFACES = "camera-foreground-residual-v1"
OBSTACLE_SURFACES = "camera-obstacle-residual-v1"
OBSTACLE_VOXEL_FUSION = "obstacle-voxel-fusion-v1"
ADAPTIVE_OBSTACLE_FUSION = "obstacle-voxel-fusion-v2"
VERIFIED_OBSTACLE_FUSION = "obstacle-voxel-fusion-v3"
CONTEXTUAL_OBSTACLE_FUSION = "obstacle-voxel-fusion-v4"
FOREGROUND_CLASSES = (VEHICLE, OBSTACLE)


class ForegroundSurfaces(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(feature_count, 32), nn.SiLU(),
            nn.Linear(32, 24), nn.SiLU(),
            nn.Linear(24, 3),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("enabled", torch.ones(len(FOREGROUND_CLASSES), dtype=torch.bool))

    def classes(self):
        return tuple(category for category, active in zip(FOREGROUND_CLASSES, self.enabled.tolist(), strict=True)
                     if active)

    def forward(self, features, probabilities, depth):
        residual = self.layers(features)
        logits = probabilities.clamp_min(1e-9).log().clone()
        logits[..., list(FOREGROUND_CLASSES)] += residual[..., :2] * self.enabled
        log_depth = depth.log() + 1.5 * residual[..., 2].tanh()
        return logits, log_depth.exp().clamp(.25, MAX_DEPTH_METERS)


class ObstacleVoxelFusion(nn.Module):
    """Learn obstacle confidence from both projections and nearby scene evidence."""

    def __init__(self, grid_shape, origin, edge, *, adaptive=False, verify=False, contextual=False):
        super().__init__()
        depth, forward, lateral = grid_shape
        x, y, z = (start + (torch.arange(count) + .5) * spacing
                   for count, start, spacing in zip((forward, lateral, depth), origin, edge, strict=True))
        z, x, y = torch.meshgrid(z / 4, x / 25, y / 5, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y, z)), persistent=False)
        self.register_buffer("bias_offset", torch.zeros(()))
        self.register_buffer("retention", torch.ones(()))
        self.network = nn.Sequential(nn.Linear(13, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1))
        self.scene_gate = (nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)) if adaptive else None)
        self.register_buffer("gate_bias", torch.zeros(()), persistent=adaptive)
        self.verification = self.verification_network() if verify else None
        self.verification_context = self.context_network() if contextual else None

    @staticmethod
    def verification_network():
        return nn.Sequential(nn.Linear(38, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    @staticmethod
    def context_network():
        return nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def features(self, original, calibrated, geometry, road):
        original = original.float().unsqueeze(1) / 255
        calibrated = calibrated.float().unsqueeze(1) / 255
        geometry = geometry.float().unsqueeze(1)
        road = (road.float().amax(dim=1, keepdim=True) / 255).unsqueeze(1).expand_as(original)
        maximum = F.max_pool3d(torch.cat((original, calibrated), dim=1), 3, stride=1, padding=1)
        mean = F.avg_pool3d(torch.cat((original, calibrated, geometry.clamp_min(0)), dim=1), 3, stride=1, padding=1)
        surface = original.amax(dim=2, keepdim=True).expand_as(original)
        coords = self.coordinates.unsqueeze(0).expand(len(original), -1, -1, -1, -1)
        return torch.cat((original, calibrated, geometry, road, maximum, mean, surface, coords), dim=1).movedim(1, -1)

    def forward(self, original, calibrated, geometry, road, *, pedestrian=None, vehicle=None):
        evidence = torch.maximum(original, calibrated)
        occupied = evidence > 0
        local = self.features(original, calibrated, geometry, road)
        support = local[occupied]
        confidence = (self.network(support).squeeze(-1) + self.bias_offset).sigmoid()
        result = torch.zeros_like(evidence)
        fused = evidence[occupied].float() * confidence
        blend = self.mix(original, calibrated).expand_as(evidence)[occupied]
        result[occupied] = torch.lerp(original[occupied].float(), fused, blend).round().to(torch.uint8)
        if self.verification is not None:
            active, inputs = self.verification_features(original, calibrated, result, local)
            reduction = self.verification(inputs).flatten()
            if self.verification_context is not None:
                context = self.surrounding_features(original, calibrated, pedestrian, vehicle)
                strength = self.verification_context(context).flatten().clamp(0., 1.)
                reduction = reduction * strength[active.nonzero(as_tuple=True)[0]]
            result[active] = (result[active].float() * (1. - reduction.clamp(0., .92))).round().to(torch.uint8)
        return result

    def verification_features(self, original, calibrated, fused, local):
        active = fused > 0
        context = self.scene_features(original, calibrated)
        batch_ids = active.nonzero(as_tuple=True)[0]
        strength = fused[active].float().unsqueeze(-1) / 255
        return active, torch.cat((local[active], context[batch_ids], strength), dim=1)

    def surrounding_features(self, original, calibrated, pedestrian, vehicle):
        return torch.cat((self.scene_features(original, calibrated), self.scene_features(pedestrian, vehicle)), dim=1)

    def mix(self, original, calibrated):
        if self.scene_gate is None:
            return self.retention
        gate = self.scene_gate(self.scene_features(original, calibrated)).flatten()
        return (self.retention * (gate + self.gate_bias).sigmoid()).reshape(-1, 1, 1, 1)

    def scene_features(self, original, calibrated):
        x = self.coordinates[0, 0, :, 0] * 25
        y = self.coordinates[1, 0, 0, :] * 5
        z = self.coordinates[2, :, 0, 0] * 4
        stack = torch.stack((original, calibrated), dim=1).float() / 255
        forward_view = stack[:, :, (z >= -.5) & (z < 2.25), :, :][..., y.abs() <= 1.5]
        pooled = []
        for start, stop in ((2.25, 6.), (6., 9.75), (9.75, 13.5), (13.5, 18.)):
            region = forward_view[..., (x >= start) & (x < stop), :]
            strips = region.mean(dim=(2, 4))
            pooled.extend((5 * strips.mean(dim=-1), 5 * strips.amax(dim=-1), region.amax(dim=(2, 3, 4))))
        return torch.cat(pooled, dim=1)
