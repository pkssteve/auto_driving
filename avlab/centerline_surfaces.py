"""Learn centerline evidence at native camera resolution and lift it into 3D."""

from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.surround import CAMERA_NAMES, GRID_SHAPE, vehicle_rays


CENTERLINE_SURFACES = "rgb-centerline-surfaces-v1"


class CenterlineSurfaces(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(3 * DEPTH_STRIDE**2, 20, 3, padding=1), nn.SiLU(),
            nn.Conv2d(20, 20, 3, padding=1), nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.Conv2d(20, 24, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, dilation=3, padding=3), nn.SiLU(),
        )
        # Separate ordinary paint from background and from the shared centerline.
        self.label = nn.Sequential(
            nn.Conv2d(44, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 3 * DEPTH_STRIDE**2, 1),
        )
        self.register_buffer("views", torch.zeros(len(CAMERA_NAMES), dtype=torch.bool))
        self.register_buffer("confidence", torch.tensor(.7))
        origins, rays = vehicle_rays(stride=1)
        self.register_buffer("origins", origins, persistent=False)
        self.register_buffer("rays", rays, persistent=False)

    def forward(self, images):
        red, green, blue = images.movedim(-1, 1).float().unbind(1)
        # Normalize luminance and chroma separately so small color differences survive bright exposures.
        color = torch.stack(((red + green + blue) / 765 - .5, (red - green) / 64, (green - blue) / 64), dim=1)
        nearby = self.local(F.pixel_unshuffle(color, DEPTH_STRIDE))
        labels = self.label(torch.cat((nearby, self.context(nearby)), dim=1))
        return F.pixel_shuffle(labels, DEPTH_STRIDE)

    def lift(self, geometry, scores, views, depths=None):
        """Project per-view confidence along calibrated rays. Depth is optional for labelled evaluation."""
        origins, rays = self.origins[views], self.rays[views]
        if depths is None:
            depths = (origins[..., 2] / (-rays[..., 2]).clamp_min(.01)).expand_as(scores)
        in_range = (depths >= .25) & (depths < MAX_DEPTH_METERS - .1)
        indices, valid = geometry.voxel_indices(origins + rays * depths.unsqueeze(-1), in_range)
        values = scores.mul(255).round().to(torch.uint8).flatten(1) * valid
        grid = values.new_zeros((len(scores), prod(GRID_SHAPE)))
        return grid.scatter_reduce_(1, indices, values, reduce="amax").unflatten(1, GRID_SHAPE)

    def project(self, geometry, images):
        selected = images[:, self.views]
        scores = self(selected.flatten(0, 1)).softmax(1)[:, 2].unflatten(0, selected.shape[:2])
        accepted = torch.where(scores >= self.confidence, scores, 0.)
        return self.lift(geometry, accepted, self.views)
