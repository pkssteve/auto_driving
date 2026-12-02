"""Estimate the forward lane direction from camera samples on the road plane."""

from math import atan2, cos, radians, sin, tan

import numpy as np
import torch
from torch import nn

from avlab.camera_rig import CAMERA_RIGS, IMAGE_SHAPE, MODEL_Y_2025, policy_camera_names


LANE_STEERING = "camera-ground-plane-v1"
LANE_BOUNDARIES = "camera-lane-boundaries-v1"
EGO_LANE_BOUNDARIES = "camera-lane-boundaries-v2"
LANE_VIEWS = ("front_main", "front_bumper")
FORWARD = np.linspace(4.25, 13.25, 37, dtype=np.float32)
LATERAL = np.linspace(-6.0, 6.0, 81, dtype=np.float32)
LOOKAHEAD_M = 8.0
MAX_LANE_ANGLE = 0.28
ROAD_FEATURE_COUNT = 32 * 4 * 8
ROAD_HIDDEN_COUNT = 64
LANE_CONTROL_INPUTS = 6
LANE_CONTROL_HIDDEN = 32
LANE_POSE_CONTEXT = "camera-lane-pose-v1"
LANE_POSE_SCALE = (1.0, 4.0, 4.0)


class SteeringRange(nn.Module):
    """Scale only the bounded steering output into the policy's action range."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def forward(self, actions):
        return torch.cat((actions[..., :1] * self.limit, actions[..., 1:]), dim=-1)


def encode_road_surface(encoder, ground):
    # The crop leaves room to rotate or translate the source grid during training.
    return encoder(ground[..., 4:-4, 14:-14])


class LaneProjection:
    """Reconstruct flat-road luminance and paint evidence in vehicle coordinates."""

    def __init__(self, forward=FORWARD, lateral=LATERAL, *, margin=0):
        height, width, _ = IMAGE_SHAPE
        x, y = np.meshgrid(forward, lateral, indexing="ij")
        points = np.stack((x, y, np.zeros_like(x)), axis=-1)
        self.flank = round(0.3 / (lateral[1] - lateral[0]))
        names = policy_camera_names(MODEL_Y_2025)
        mounts = {mount.name: mount for mount in CAMERA_RIGS[MODEL_Y_2025]}
        self.views = []
        for name in LANE_VIEWS:
            mount = mounts[name]
            pitch, yaw = radians(mount.pitch), radians(mount.yaw)
            focal = width / (2 * tan(radians(mount.fov) / 2))
            forward = np.array((cos(pitch) * cos(yaw), cos(pitch) * sin(yaw), sin(pitch)))
            right = np.array((-sin(yaw), cos(yaw), 0))
            up = np.array((-sin(pitch) * cos(yaw), -sin(pitch) * sin(yaw), cos(pitch)))
            relative = points - (mount.x, mount.y, mount.z)
            depth = relative @ forward
            u = width / 2 - 0.5 + focal * (relative @ right) / depth.clip(0.1)
            v = height / 2 - 0.5 - focal * (relative @ up) / depth.clip(0.1)
            valid = (depth > 0) & (u >= margin) & (u < width - 1 - margin) & (v >= margin) & (v < height - 1 - margin)
            column = u.clip(0, width - 2).astype(np.intp)
            row = v.clip(0, height - 2).astype(np.intp)
            self.views.append((names.index(name), row, column, (v - row).clip(0, 1).astype(np.float32),
                               (u - column).clip(0, 1).astype(np.float32), valid))

    def __call__(self, cameras):
        fields = []
        for index, row, column, dv, du, valid in self.views:
            luma = cameras[index].astype(np.float32) @ np.array((0.25, 0.5, 0.25), dtype=np.float32)
            top = luma[row, column] * (1 - du) + luma[row, column + 1] * du
            bottom = luma[row + 1, column] * (1 - du) + luma[row + 1, column + 1] * du
            ground = top * (1 - dv) + bottom * dv
            # Compare both sides of a bright marking, independently in each camera.
            paint = np.zeros_like(ground)
            flank = self.flank
            middle = np.s_[:, flank:-flank]
            left, right = np.s_[:, :-2 * flank], np.s_[:, 2 * flank:]
            contrast = ground[middle] - np.maximum(ground[left], ground[right])
            paint[middle] = (contrast / 36).clip(0, 1) * (valid[middle] & valid[left] & valid[right])
            relative_luma = ((ground - np.median(ground[valid])) / 48).clip(-1, 1) * valid
            fields.extend((relative_luma, paint))
        return np.stack(fields)


class LaneBoundaryTracker:
    """Follow a pair of painted boundaries on successive road-plane observations."""

    def __init__(self, *, require_ego_in_lane=False):
        forward = np.linspace(3.5, 13, 39, dtype=np.float32)
        lateral = np.linspace(-6, 6, 241, dtype=np.float32)
        self.projection = LaneProjection(forward, lateral, margin=2)
        self.rows = np.arange(len(forward))[None, :]
        # A bank of vehicle-relative lane centers, headings, and mild curves.
        center, heading, curvature = (batch.ravel() for batch in np.meshgrid(
            np.arange(-2.25, 2.251, .075), np.arange(-.26, .261, .02), np.arange(-.006, .0061, .003), indexing="ij"))
        self.heading = heading
        self.near_center = center - 3 * heading + 9 * curvature  # 2 m forward.
        self.lookahead = center + 3 * heading + 9 * curvature   # 8 m forward.
        ego_center = center - 5 * heading + 25 * curvature
        values = center[:, None] + heading[:, None] * (forward - 5) + curvature[:, None] * (forward - 5)**2
        self.boundaries = []
        for half_width in (1.7, 1.85, 2.0):
            sides = []
            for offset in (-half_width, half_width):
                index = np.rint((values + offset - lateral[0]) * 20).astype(np.intp)
                sides.append((index.clip(0, len(lateral) - 1), (index >= 0) & (index < len(lateral))))
            # A bright neighboring lane can otherwise score higher than the ego lane.
            eligible = np.abs(ego_center) < half_width if require_ego_in_lane else True
            self.boundaries.append((sides, eligible))
        self.prior_cost = 1.5 * np.abs(self.near_center) + 12 * np.abs(heading) + 100 * np.abs(curvature)
        self.reset()

    def reset(self):
        self.previous = None
        self.angle = None
        self.missed_observations = 0

    def update(self, cameras):
        projected = self.projection(cameras)
        evidence = (36 * np.maximum(projected[1], projected[3]) - 3).clip(0, 35)
        for shift in (1, 2):
            nearby = np.maximum(evidence[:, :-2 * shift], evidence[:, 2 * shift:])
            evidence[:, shift:-shift] = np.maximum(evidence[:, shift:-shift], 0.90 * nearby)
        cost = self.prior_cost
        if self.previous is not None:
            center, heading = self.previous
            shift = np.abs(self.near_center - center)
            turn = np.abs(self.heading - heading)
            cost = np.where((shift <= 1.05) & (turn <= .16), cost + 4 * shift + 15 * turn, np.inf)
        best_score, best = -np.inf, None
        for sides, eligible in self.boundaries:
            left, right = ((evidence[self.rows, indices] * valid).mean(1) for indices, valid in sides)
            support = np.minimum(left, right)
            scores = np.where(eligible & (support >= 1.25), left + right + 0.50 * support - cost, -np.inf)
            index = scores.argmax()
            if scores[index] > best_score:
                best_score, best = scores[index], index
        if best is None:
            # Let a brief missed exposure decay toward straight driving.
            self.missed_observations += 1
            if self.missed_observations >= 2:
                self.reset()
            elif self.angle is not None:
                self.angle *= 0.5
        else:
            self.previous = self.near_center[best], self.heading[best]
            self.angle = atan2(self.lookahead[best], LOOKAHEAD_M)
            self.missed_observations = 0

    @property
    def pose(self):
        if self.previous is None or self.angle is None:
            return 0.0, 0.0, 0.0
        near, heading = self.previous
        return near, heading, self.angle

    def __call__(self, cameras):
        self.update(cameras)
        return self.angle


class LaneAngleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2 * len(LANE_VIEWS), 16, 5, padding=2, stride=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1, stride=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1, stride=2), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(),
        )
        self.angle = nn.Sequential(nn.Linear(ROAD_FEATURE_COUNT, ROAD_HIDDEN_COUNT), nn.SiLU(),
                                   nn.Linear(ROAD_HIDDEN_COUNT, 1), nn.Tanh())

    def forward(self, ground):
        return self.angle(encode_road_surface(self.features, ground)).squeeze(-1) * MAX_LANE_ANGLE
