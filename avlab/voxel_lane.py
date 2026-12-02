"""Learn lane geometry from the ego-frame semantic voxel reconstruction."""

import torch
from torch import nn

from avlab.semantic_labels import CENTERLINE, LANE_LINE, ROAD
from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE


VOXEL_LANE_CONTEXT = "semantic-voxel-lane-v1"
FORWARD = tuple(GRID_ORIGIN[0] + (index + .5) * VOXEL_EDGE[0] for index in range(18, 42))
LATERAL = tuple(GRID_ORIGIN[1] + (index + .5) * VOXEL_EDGE[1] for index in range(GRID_SHAPE[2]))


def lane_volume(semantics):
    """Pool ground-level semantic evidence along its vertical axis."""
    return semantics[:, (ROAD, LANE_LINE, CENTERLINE), :4, 18:42].amax(dim=2).float() / 255


def attenuate_lane_markings(semantics, strength):
    """Change lane-paint evidence for a recorded test while retaining road and centerline."""
    if strength == 1.0:
        return semantics
    evidence = semantics.clone()
    evidence[LANE_LINE] = (evidence[LANE_LINE].float() * strength).round().to(evidence.dtype)
    return evidence


class VoxelLaneEncoder(nn.Module):
    """Infer center, direction and lookahead in the policy's lane-pose units."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, 5, padding=2), nn.SiLU(),
            nn.Conv2d(16, 20, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(24 * 6 * 12, 64), nn.SiLU(), nn.Linear(64, 3),
        )

    def forward(self, volume):
        return self.layers(volume)
