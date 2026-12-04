"""Camera reconstruction, semantic supervision, and direct three-pedal driving."""

from collections import Counter
from dataclasses import dataclass
from math import exp, isfinite, log, prod

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset, WeightedRandomSampler

from avlab.camera_rig import DEPTH_STRIDE, MAX_DEPTH_METERS
from avlab.centerline_surfaces import CENTERLINE_SURFACES, CenterlineSurfaces
from avlab.foreground_surfaces import (
    ADAPTIVE_OBSTACLE_FUSION, CONTEXTUAL_OBSTACLE_FUSION, FOREGROUND_SURFACES, OBSTACLE_SURFACES,
    OBSTACLE_VOXEL_FUSION, VERIFIED_OBSTACLE_FUSION,
    ForegroundSurfaces, ObstacleVoxelFusion,
)
from avlab.lane_steering import (
    EGO_LANE_BOUNDARIES, LANE_BOUNDARIES, LANE_CONTROL_HIDDEN, LANE_CONTROL_INPUTS, LANE_POSE_CONTEXT, LANE_POSE_SCALE,
    LANE_STEERING, ROAD_FEATURE_COUNT, ROAD_HIDDEN_COUNT,
    LaneAngleModel, LaneBoundaryTracker, LaneProjection, SteeringRange, encode_road_surface,
)
from avlab.longitudinal import REGEN_DECEL_MPS2, speed_control_pedals
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED, route_steering
from avlab.semantic_labels import CENTERLINE, CLASSES, LANE_LINE, OBSTACLE, PEDESTRIAN, ROAD, VEHICLE
from avlab.surround import CAMERA_NAMES, GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE, RGBWorld, _episode_directories, _save_checkpoint, world_metadata
from avlab.vision import ImitationDataset
from avlab.voxel_lane import VOXEL_LANE_CONTEXT, VoxelLaneEncoder, lane_volume


VOXELS = prod(GRID_SHAPE)
CLASS_COUNT = len(CLASSES)
IGNORE = 255
DEPTH_REFINEMENT = "camera-depth-residual-v1"
CONTEXT_DEPTH_REFINEMENT = "camera-context-depth-residual-v1"
PEDAL_DECODING = "signed-pedals-v1"
PEDAL_SPEED_CONTEXT = "measured-overspeed-v1"
PEDAL_HAZARD_CONTEXT = "voxel-hazard-pedals-v1"
PEDAL_RECOVERY_CONTEXT = "voxel-pedal-recovery-v1"
PEDAL_RECOVERY_BLEND = "voxel-pedal-recovery-blend-v1"
PEDAL_RECOVERY_REPAIR = "voxel-pedal-recovery-repair-v1"
PEDAL_RECOVERY_CROSSING = "voxel-pedal-recovery-crossing-v1"
PEDAL_RECOVERY_PHASE = "voxel-pedal-recovery-phase-v1"
CROSSING_LANE_CONTEXT = "voxel-crossing-lane-v1"
CROSSING_CORRECTION_BOUNDS = (-.80, 1.20)
CORRIDOR_CONTEXT = "forward-semantic-corridor-v1"
MOTION_CONTEXT = "pedestrian-motion-v1"
MOTION_FEATURE_COUNT = 55
YIELD_HISTORY = "pedal-history-v1"
YIELD_FEATURE_COUNT = 2
STEERING_CONTEXT = "front-wheel-angle-v1"
STEERING_ANGLE_SCALE_DEG = 45.0
ROAD_CONTEXT = "camera-road-surface-v1"
REGEN_CONTEXT = "applied-regenerative-deceleration-v1"
STEERING_LANE_READOUT = "separate-voxel-lane-readout-v1"
PEDESTRIAN_SURFACES = "rgb-pedestrian-surfaces-v1"
PEDESTRIAN_LABEL_RESIDUAL = "pedestrian-label-residual-v1"
PEDESTRIAN_CONFIDENCE = 0.45


def semantic_metadata():
    return {
        "format": 1, "reconstruction": world_metadata(), "classes": CLASSES,
        "voxel_semantics": "uint8 per-class confidence, 0 = no evidence",
        "policy_inputs": ("semantic_volume", "geometry_volume", "ego_speed_normalized"),
        "action": ("steering", "accelerator", "friction_brake"),
    }


class CameraDepthResidual(nn.Module):
    """Refine camera depth before projecting the classified surfaces."""

    def __init__(self, *, contextual=False):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(7 + CLASS_COUNT, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 16, 3, dilation=3, padding=3), nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.context_gate = nn.Linear(len(CAMERA_NAMES) * 16 * 4, 1) if contextual else None
        self.context_adjustment = nn.Conv2d(16, 1, 1) if contextual else None

    @staticmethod
    def context_features(features):
        pooled = F.adaptive_avg_pool2d(features, (2, 2)).flatten(1)
        return pooled.reshape(-1, len(CAMERA_NAMES) * pooled.shape[-1])

    def refinement_features(self, images, log_depth, probabilities, rays, view_mask=None):
        rgb = images[:, :, ::DEPTH_STRIDE, ::DEPTH_STRIDE].movedim(-1, 2).float() / 255
        directions = rays.movedim(-1, 1).expand(len(images), -1, -1, -1, -1)
        inputs = torch.cat((rgb, directions, log_depth.unsqueeze(2) / 4, probabilities), dim=2)
        if view_mask is not None:
            inputs = inputs[view_mask]
        else:
            inputs = inputs.flatten(0, 1)
        return self.layers[:-1](inputs)

    def forward(self, images, log_depth, probabilities, rays, view_mask=None):
        features = self.refinement_features(images, log_depth, probabilities, rays, view_mask)
        if view_mask is not None:
            log_depth = log_depth[view_mask]
        shift = self.layers[-1](features).squeeze(1).reshape(log_depth.shape)
        if self.context_gate is not None:
            if view_mask is not None:
                raise ValueError("Contextual depth requires the complete camera rig.")
            weight = self.context_gate(self.context_features(features)).sigmoid()
            correction = self.context_adjustment(features).reshape(log_depth.shape)
            shift = shift + weight[:, :, None, None] * correction
        return (log_depth + shift.tanh() * 1.5).clamp(log(0.25), log(MAX_DEPTH_METERS))


class PedestrianSurfaces(nn.Module):
    """Retain the four RGB samples around each pedestrian grid ray."""

    def __init__(self, *, refine_labels=False):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(3 * DEPTH_STRIDE**2, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.Conv2d(24, 24, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, dilation=3, padding=3), nn.SiLU(),
        )
        self.label = nn.Conv2d(48, 1, 1)
        self.label_residual = self.residual_head(self.label.in_channels) if refine_labels else None
        self.depth = nn.Sequential(nn.Conv2d(49, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
        self.register_buffer("score_offset", torch.tensor(0.0))
        nn.init.zeros_(self.depth[-1].weight)
        nn.init.zeros_(self.depth[-1].bias)

    @staticmethod
    def residual_head(channels):
        head = nn.Sequential(nn.Linear(channels, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def image_features(self, images):
        rgb = F.pixel_unshuffle(images.movedim(-1, 1).float() / 255, DEPTH_STRIDE)
        local = self.local(rgb)
        return torch.cat((local, self.context(local)), dim=1)

    def forward(self, images, log_depth):
        features = self.image_features(images)
        logit = self.label(features).squeeze(1) - self.score_offset
        if self.label_residual is not None:
            logit = logit + self.label_residual(features.movedim(1, -1)).squeeze(-1)
        shift = self.depth(torch.cat((features, log_depth.unsqueeze(1) / 4), dim=1)).squeeze(1)
        depth = (log_depth + shift.tanh() * 1.5).clamp(log(0.25), log(MAX_DEPTH_METERS))
        return logit, depth


class SemanticWorld(nn.Module):
    def __init__(self, *, refine_depth=False, contextual_depth=False, pedestrian_surfaces=False,
                 refine_pedestrian_labels=False, centerline_surfaces=False, foreground_surfaces=False,
                 obstacle_surfaces=False, obstacle_voxel_fusion=None):
        super().__init__()
        self.depth = RGBWorld()
        self.local = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(32, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, CLASS_COUNT, 1),
        )
        self.depth_residual = CameraDepthResidual(contextual=contextual_depth) if refine_depth else None
        self.pedestrians = PedestrianSurfaces(refine_labels=refine_pedestrian_labels) if pedestrian_surfaces else None
        self.centerlines = CenterlineSurfaces() if centerline_surfaces else None
        self.foreground_feature_count = self.classifier[-1].in_channels + CLASS_COUNT + 8
        self.foreground = ForegroundSurfaces(self.foreground_feature_count) if foreground_surfaces else None
        self.obstacles = ForegroundSurfaces(self.foreground_feature_count) if obstacle_surfaces else None
        if self.obstacles is not None:
            self.obstacles.enabled[0] = False
        self.obstacle_fusion = (
            ObstacleVoxelFusion(GRID_SHAPE, GRID_ORIGIN, VOXEL_EDGE,
                                adaptive=obstacle_voxel_fusion in (ADAPTIVE_OBSTACLE_FUSION, VERIFIED_OBSTACLE_FUSION,
                                                                  CONTEXTUAL_OBSTACLE_FUSION),
                                verify=obstacle_voxel_fusion in (VERIFIED_OBSTACLE_FUSION, CONTEXTUAL_OBSTACLE_FUSION),
                                contextual=obstacle_voxel_fusion == CONTEXTUAL_OBSTACLE_FUSION)
            if obstacle_voxel_fusion else None
        )

    def classification_features(self, images, depth_m, view_mask=None):
        rgb = images[:, :, ::DEPTH_STRIDE, ::DEPTH_STRIDE].movedim(-1, 2).float() / 255
        rays = self.depth.rays[..., 1:].movedim(-1, 1).expand(len(images), -1, -1, -1, -1)
        distance = depth_m.clamp_min(0.25).log() / 4.0
        features = torch.cat((rgb, rays, distance.unsqueeze(2)), dim=2).flatten(0, 1)
        if view_mask is not None:
            features = features[view_mask.flatten()]
        local = self.local(features)
        context = F.interpolate(self.context(local), size=local.shape[-2:], mode="bilinear", align_corners=False)
        return self.classifier[:-1](torch.cat((local, context), dim=1))

    def classify(self, images, depth_m, view_mask=None):
        logits = self.classifier[-1](self.classification_features(images, depth_m, view_mask))
        return logits.unflatten(0, images.shape[:2]) if view_mask is None else logits

    def project(self, depth_m, labels, confidence=None):
        travel = self.depth.rays * depth_m.unsqueeze(-1)
        indices, valid = self.depth.voxel_indices(
            self.depth.origins + travel, (depth_m >= 0.25) & (depth_m < MAX_DEPTH_METERS - 0.1),
        )
        destinations = indices + VOXELS * labels.flatten(1).long()
        values = valid.to(torch.uint8) * 255
        if confidence is not None:
            values = valid.to(torch.uint8) * (confidence.flatten(1) * 255).round().to(torch.uint8)
        grid = values.new_zeros((len(values), VOXELS * CLASS_COUNT))
        grid.scatter_reduce_(1, destinations, values, reduce="amax", include_self=True)
        return grid.view(-1, CLASS_COUNT, *GRID_SHAPE)

    def project_ground(self, probabilities, semantics, *, soft=False):
        """Lift learned ground labels using calibrated rays into the ego ground plane."""
        depth = self.depth.ground_log.exp().expand_as(probabilities[:, :, ROAD])
        if soft:
            travel = self.depth.origins + self.depth.rays * depth.unsqueeze(-1)
            voxels, valid = self.depth.voxel_indices(travel, (depth > .25) & (depth < MAX_DEPTH_METERS - .1))
            scores = probabilities[:, :, ROAD:CENTERLINE + 1].transpose(1, 2).flatten(2)
            scores = scores.mul(255).round().to(torch.uint8) * valid[:, None]
            ground = scores.new_zeros((len(scores), scores.shape[1], VOXELS))
            ground.scatter_reduce_(2, voxels[:, None].expand_as(scores), scores, reduce="amax")
            semantics[:, ROAD:CENTERLINE + 1] = ground.unflatten(-1, GRID_SHAPE)
        else:
            confidence, labels = probabilities.max(2)
            ground = self.project(depth, labels, confidence)
            semantics[:, ROAD:CENTERLINE + 1] = ground[:, ROAD:CENTERLINE + 1]
        return semantics

    def base_surfaces(self, images):
        log_depth = self.depth.log_depth(images)
        probabilities = self.classify(images, log_depth.exp()).softmax(dim=2)
        if self.depth_residual is not None:
            log_depth = self.depth_residual(images, log_depth, probabilities, self.depth.rays)
        return log_depth, probabilities

    def surfaces(self, images):
        log_depth, probabilities = self.base_surfaces(images)
        if self.pedestrians is not None:
            logits, pedestrian_depth = self.pedestrians(images.flatten(0, 1), log_depth.flatten(0, 1))
            p = logits.unflatten(0, images.shape[:2]).sigmoid()
            other = torch.cat((probabilities[:, :, :PEDESTRIAN], probabilities[:, :, PEDESTRIAN + 1:]), dim=2)
            other = F.normalize(other, p=1, dim=2) * (1 - p.unsqueeze(2))
            probabilities = torch.cat((other[:, :, :PEDESTRIAN], p.unsqueeze(2), other[:, :, PEDESTRIAN:]), dim=2)
            log_depth = torch.where(p >= PEDESTRIAN_CONFIDENCE, pedestrian_depth.reshape_as(log_depth), log_depth)
        return log_depth.exp(), probabilities

    def forward(self, images):
        depth_m, probabilities = self.surfaces(images)
        geometry = self.depth.reconstruct(depth_m)
        return geometry, self.surface_semantics(images, depth_m, probabilities, geometry=geometry)

    def surface_semantics(self, images, depth_m, probabilities, *, ground=False, geometry=None):
        confidence, labels = probabilities.max(2)
        semantics = self.project(depth_m, labels, confidence)
        if ground:
            semantics = self.project_ground(probabilities, semantics, soft=ground == "soft")
        if self.centerlines is not None:
            centerline = self.centerlines.project(self.depth, images)
            semantics[:, CENTERLINE] = torch.maximum(semantics[:, CENTERLINE], centerline)
        if self.foreground is not None or self.obstacles is not None:
            features = self.foreground_inputs(images, depth_m, probabilities)
            scores = probabilities.movedim(2, -1)
            for calibration in (self.foreground, self.obstacles):
                if calibration is not None:
                    selected = calibration.classes()
                    estimates = self._project_calibration(calibration, features, scores, depth_m)
                    if calibration is self.obstacles and self.obstacle_fusion is not None:
                        if geometry is None:
                            geometry = self.depth.reconstruct(depth_m)
                        semantics[:, OBSTACLE] = self.obstacle_fusion(
                            semantics[:, OBSTACLE], estimates[:, OBSTACLE], geometry, semantics[:, ROAD],
                            pedestrian=semantics[:, PEDESTRIAN], vehicle=semantics[:, VEHICLE],
                        )
                    else:
                        semantics[:, selected] = estimates[:, selected]
        return semantics

    def foreground_inputs(self, images, depth_m, probabilities):
        """Gather the original classifier features and calibrated camera-ray observations."""
        sampled = images[:, :, ::DEPTH_STRIDE, ::DEPTH_STRIDE].float() / 255
        hidden = self.classification_features(images, self.depth.log_depth(images).exp())
        hidden = hidden.movedim(1, -1).unflatten(0, images.shape[:2])
        rays = self.depth.rays.expand(len(images), -1, -1, -1, -1)
        plane = self.depth.ground_log.expand_as(depth_m).unsqueeze(-1) / 4
        return torch.cat((hidden, probabilities.movedim(2, -1), sampled, rays,
                          plane, depth_m.log().unsqueeze(-1) / 4), dim=-1)

    def project_foreground(self, images, depth_m, probabilities):
        features = self.foreground_inputs(images, depth_m, probabilities)
        return self._project_calibration(self.foreground, features, probabilities.movedim(2, -1), depth_m)

    def _project_calibration(self, calibration, features, scores, depth_m):
        logits, distance = calibration(features, scores, depth_m)
        confidence, labels = logits.softmax(-1).max(-1)
        return self.project(distance, labels, confidence)

    def pedestrian_pixels(self, probabilities):
        confidence = probabilities.select(-3, PEDESTRIAN)
        if self.pedestrians is not None:
            return confidence >= PEDESTRIAN_CONFIDENCE
        return (confidence >= 0.18) & (confidence >= probabilities.amax(dim=-3) - 0.16)

    def pedestrian_support(self, depth_m, probabilities):
        travel = self.depth.rays * depth_m.unsqueeze(-1)
        indices, valid = self.depth.voxel_indices(
            self.depth.origins + travel, (depth_m >= 0.25) & (depth_m < MAX_DEPTH_METERS - 0.1),
        )
        confidence = probabilities[:, :, PEDESTRIAN]
        supported = self.pedestrian_pixels(probabilities)
        values = (confidence * 255).round().to(torch.uint8).flatten(1) * (valid & supported.flatten(1))
        grid = values.new_zeros((len(values), VOXELS))
        grid.scatter_reduce_(1, indices, values, reduce="amax", include_self=True)
        return grid.view(-1, *GRID_SHAPE)


def _pedestrian_strips(support):
    x, y, z = (
        origin + (torch.arange(count, device=support.device) + 0.5) * size
        for origin, count, size in zip(GRID_ORIGIN, (GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0]), VOXEL_EDGE)
    )
    visible = support[:, (z >= -0.5) & (z < 2.5)].float().amax(1) / 255
    summaries = []
    for start, stop in ((2.25, 7.5), (7.5, 13.5), (13.5, 21)):
        ahead = visible[:, (x >= start) & (x < stop)]
        for lo, hi in ((-4.5, -1.5), (-1.5, 1.5), (1.5, 4.5)):
            region = ahead[:, :, (y >= lo) & (y < hi)].flatten(1)
            summaries.extend((region.amax(1), 4 * region.mean(1)))
    return torch.stack(summaries, dim=1)


def pedestrian_motion_features(current, previous=None, *, elapsed_s=None, travel_m=None):
    """Compare two pedestrian voxel fields after longitudinal ego compensation."""
    now = _pedestrian_strips(current)
    if previous is None:
        blank = torch.zeros_like(now)
        return torch.cat((now, blank, blank, blank[:, :1]), dim=1)
    steps = (travel_m.flatten() / VOXEL_EDGE[0]).round().long()
    ahead = torch.arange(GRID_SHAPE[1], device=current.device)[None, :] + steps[:, None]
    within = (ahead >= 0) & (ahead < GRID_SHAPE[1])
    indices = ahead.clamp(0, GRID_SHAPE[1] - 1)[:, None, :, None].expand_as(previous)
    shifted = previous.gather(2, indices).masked_fill(~within[:, None, :, None], 0)
    earlier = _pedestrian_strips(shifted)
    change = (now - earlier) / elapsed_s.reshape(-1, 1).clamp_min(0.1)
    return torch.cat((now, earlier, change.clamp(-2, 2), torch.ones_like(now[:, :1])), dim=1)


def pedal_recovery_branch(width):
    branch = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)
    return branch


class CrossingPhaseResponse(nn.Module):
    """Learn separate confidence and strength for crossing brake and release corrections."""

    def __init__(self, width):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
        self.phase = nn.Linear(24, 2)
        self.strength = nn.Linear(24, 2)
        nn.init.zeros_(self.phase.weight)
        nn.init.constant_(self.phase.bias, -3.)

    def estimates(self, features):
        hidden = self.features(features)
        logits = self.phase(hidden)
        confidence = ((logits + 3.) / 6.).clamp(0., 1.)
        magnitude = self.strength(hidden).sigmoid()
        directions = magnitude.new_tensor(CROSSING_CORRECTION_BOUNDS)
        return logits, (confidence * magnitude * directions).sum(dim=1, keepdim=True)

    def forward(self, features):
        return self.estimates(features)[1]


class CrossingLaneResponse(nn.Module):
    """Learn crossing brake pressure from projected lane and pedestrian evidence."""

    def __init__(self, recovery_width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 12, 5, padding=2), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 6)), nn.Flatten(), nn.Linear(16 * 4 * 6, 24), nn.SiLU(),
        )
        self.response = nn.Sequential(nn.Linear(24 + recovery_width, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.constant_(self.response[-1].bias[0], -3.)

    @staticmethod
    def evidence(semantics, support=None):
        pedestrian = semantics[:, PEDESTRIAN] if support is None else support
        elevated = pedestrian[:, 1:7, 18:42].amax(dim=1, keepdim=True).float() / 255
        return torch.cat((lane_volume(semantics), elevated), dim=1)

    def estimates(self, evidence, recovery):
        confidence, magnitude = self.response(torch.cat((evidence, recovery), dim=1)).unbind(dim=1)
        correction = -1.8 * ((confidence + 3.) / 6.).clamp(0., 1.) * magnitude.sigmoid()
        return confidence, correction


class PedalRecoveryBlend(nn.Module):
    """Learn how much of each pedal adjustment to use for the observed scene."""

    def __init__(self, width, *, sparse_repair=False, crossing=False, crossing_phase=False):
        super().__init__()
        self.hold = pedal_recovery_branch(width)
        self.approach = pedal_recovery_branch(width)
        self.weights = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 3))
        self.repair = self.repair_network(width) if sparse_repair else None
        self.crossing = self.repair_network(width) if crossing else None
        self.crossing_phase = CrossingPhaseResponse(width) if crossing_phase else None

    @staticmethod
    def repair_network(width):
        return nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))

    def adjustments(self, features):
        hold = self.hold(features)
        return torch.cat((hold, self.approach(features), torch.zeros_like(hold)), dim=1)

    def forward(self, features):
        correction = (self.adjustments(features) * self.weights(features).softmax(dim=1)).sum(dim=1, keepdim=True)
        if self.repair is not None:
            correction = correction + self.repair(features).clamp(0.0, .35)
        if self.crossing is not None:
            correction = correction + self.crossing(features).clamp(*CROSSING_CORRECTION_BOUNDS)
        if self.crossing_phase is not None:
            correction = correction + self.crossing_phase(features)
        return correction


class SemanticPedalPolicy(nn.Module):
    def __init__(self, *, corridor_context=False, motion_context=False, yield_history=False, steering_context=False,
                 road_context=False, regen_context=False, lane_pose_context=False, voxel_lane_context=False,
                 steering_limit=1.0, pedal_speed_context=False, pedal_hazard_context=False, pedal_recovery_context=False,
                 pedal_recovery_blend=False, pedal_recovery_repair=False, pedal_recovery_crossing=False,
                 pedal_recovery_phase=False, crossing_lane_context=False, steering_lane_readout=False):
        super().__init__()
        self.corridor_context = corridor_context
        self.motion_context = motion_context
        self.yield_history = yield_history
        self.steering_context = steering_context
        self.road_context = road_context
        self.regen_context = regen_context
        self.lane_pose_context = lane_pose_context
        self.voxel_lane = VoxelLaneEncoder() if voxel_lane_context else None
        self.steering_lane_readout = None
        if steering_lane_readout:
            if self.voxel_lane is None or not (lane_pose_context and steering_context and regen_context and pedal_speed_context):
                raise ValueError("A separate steering readout requires the measured pedal and voxel lane policy.")
            lane_readout = self.voxel_lane.layers[-1]
            self.steering_lane_readout = nn.Linear(lane_readout.in_features, lane_readout.out_features)
        self.steering_limit = steering_limit
        self.corridor_ranges = ((2.25, 5.25), (5.25, 8.25), (8.25, 12.0), (12.0, 18.0))
        corridor_width = len(self.corridor_ranges) * (OBSTACLE - VEHICLE + 1) * 3 if corridor_context else 0
        context_width = corridor_width
        if motion_context:
            context_width += MOTION_FEATURE_COUNT
        if yield_history:
            context_width += YIELD_FEATURE_COUNT
        if steering_context:
            context_width += 1
        if road_context:
            context_width += ROAD_FEATURE_COUNT
        if regen_context:
            context_width += 1
        if lane_pose_context:
            context_width += LANE_CONTROL_INPUTS
        self.encoder = nn.Sequential(
            nn.Conv2d((CLASS_COUNT + 1) * GRID_SHAPE[0], 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 4)), nn.Flatten(),
        )
        hidden = 96 + (ROAD_HIDDEN_COUNT if road_context else 0) + (LANE_CONTROL_HIDDEN if lane_pose_context else 0)
        encoder_width = 32 * 6 * 4
        self.head = nn.Sequential(nn.Linear(encoder_width + 1 + context_width, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 3), nn.Tanh())
        self.pedal_speed = nn.Linear(1, 2, bias=False) if pedal_speed_context else None
        if self.pedal_speed is not None:
            nn.init.zeros_(self.pedal_speed.weight)
        self.pedal_hazard = None
        if pedal_hazard_context:
            if not (pedal_speed_context and corridor_context and motion_context):
                raise ValueError("Hazard pedals require voxel corridor and motion features and measured speed.")
            hazard_width = 1 + corridor_width + MOTION_FEATURE_COUNT
            self.hazard_inputs = slice(encoder_width, encoder_width + hazard_width)
            self.pedal_hazard = nn.Sequential(nn.Linear(hazard_width, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.pedal_hazard[-1].weight)
            nn.init.zeros_(self.pedal_hazard[-1].bias)
        self.pedal_recovery = None
        self.crossing_lane = None
        self.base_feature_count = self.head[0].in_features
        if crossing_lane_context and not (pedal_recovery_context and pedal_recovery_phase):
            raise ValueError("The crossing lane response requires the crossing phase policy.")
        if pedal_recovery_context:
            if not (pedal_hazard_context and yield_history and regen_context and voxel_lane_context):
                raise ValueError("Pedal recovery requires voxel hazards, pedal history, and regeneration telemetry.")
            self.recovery_context_start = encoder_width
            width = context_width + 4
            self.pedal_recovery = (PedalRecoveryBlend(width, sparse_repair=pedal_recovery_repair,
                                                     crossing=pedal_recovery_crossing, crossing_phase=pedal_recovery_phase)
                                   if pedal_recovery_blend else pedal_recovery_branch(width))
            if crossing_lane_context:
                self.crossing_lane = CrossingLaneResponse(width)
        if steering_limit != 1.0:
            self.head.append(SteeringRange(steering_limit))
        if corridor_context:
            x, y, z = (
                origin + (torch.arange(count) + 0.5) * size
                for origin, count, size in zip(GRID_ORIGIN, (GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0]), VOXEL_EDGE)
            )
            self.register_buffer("corridor_z", (z >= -0.50) & (z < 2.25), persistent=False)
            self.register_buffer("corridor_y", y.abs() <= 1.5, persistent=False)
            self.register_buffer("corridor_x", x, persistent=False)

    def context_features(self, semantics, speed):
        foreground = semantics[:, VEHICLE:OBSTACLE + 1].float() / 255
        visible = foreground[:, :, self.corridor_z].amax(dim=2)[..., self.corridor_y]
        summaries = []
        for lo, hi in self.corridor_ranges:
            region = visible[:, :, (self.corridor_x >= lo) & (self.corridor_x < hi)].flatten(2)
            summaries.extend((region.amax(2), 4 * region.mean(2), 4 * region.mean(2) * speed))
        return torch.cat(summaries, dim=1)

    def encode_context(self, geometry, semantics, speed):
        inputs = torch.cat((geometry.float(), semantics.flatten(1, 2).float() / 255), dim=1)
        velocity = speed.reshape(-1, 1)
        features = (self.encoder(inputs), velocity)
        if self.corridor_context:
            features += (self.context_features(semantics, velocity),)
        return torch.cat(features, dim=1)

    def steering_lane_pose(self, lane):
        if self.steering_lane_readout is None:
            return self.voxel_lane(lane)
        return self.steering_lane_readout(self.voxel_lane.layers[:-1](lane))

    def input_features(self, geometry, semantics, speed, motion=None, brake_history=None, *, steering_angle_deg=None,
                       road_features=None, regenerative_decel_mps2=None, lane_pose=None, pedestrian_support=None):
        if self.pedal_speed is not None:
            speed = speed.clamp(max=1.)
        features = self.encode_context(geometry, semantics, speed)
        if self.motion_context:
            if motion is None:
                raise ValueError("A motion-enabled policy requires pedestrian motion features.")
            features = torch.cat((features, motion), dim=1)
        if self.yield_history:
            if brake_history is None:
                raise ValueError("The yield policy requires its recent brake history.")
            features = torch.cat((features, brake_history), dim=1)
        if self.steering_context:
            if steering_angle_deg is None:
                raise ValueError("This driving policy requires the measured front wheel angle in degrees.")
            angle = steering_angle_deg.reshape(-1, 1) / STEERING_ANGLE_SCALE_DEG
            features = torch.cat((features, angle), dim=1)
        if self.road_context:
            if road_features is None:
                raise ValueError("This driving policy requires a camera road-surface observation.")
            features = torch.cat((features, road_features), dim=1)
        if self.regen_context:
            if regenerative_decel_mps2 is None:
                raise ValueError("This driving policy requires applied regenerative deceleration in m/s².")
            regen = regenerative_decel_mps2.reshape(-1, 1) / REGEN_DECEL_MPS2
            features = torch.cat((features, regen), dim=1)
        if self.lane_pose_context:
            if self.voxel_lane is not None:
                lane = lane_volume(semantics)
                if self.steering_lane_readout is None:
                    pose = self.voxel_lane(lane)
                else:
                    latent = self.voxel_lane.layers[:-1](lane)
                    pose = self.voxel_lane.layers[-1](latent)
            else:
                if lane_pose is None:
                    raise ValueError("This driving policy requires a camera lane pose.")
                pose = lane_pose * lane_pose.new_tensor(LANE_POSE_SCALE)
            features = torch.cat((features, pose, speed.reshape(-1, 1), angle, regen), dim=1)
        if self.crossing_lane is not None:
            crossing = self.crossing_lane.encoder(self.crossing_lane.evidence(semantics, pedestrian_support))
            features = torch.cat((features, crossing), dim=1)
        if self.steering_lane_readout is not None:
            # Keep the original lane pose in the context used by both pedal branches.
            features = torch.cat((features, self.steering_lane_readout(latent)), dim=1)
        return features

    def steering_features(self, features):
        context = features[:, :self.base_feature_count]
        if self.steering_lane_readout is not None:
            context = context.clone()
            context[:, -LANE_CONTROL_INPUTS:-3] = features[:, -3:]
        return context

    def speed_adjusted_logits(self, features, speed):
        context = features[:, :self.base_feature_count]
        logits = self.head[2](self.head[1](self.head[0](context)))
        steering = logits[:, :1]
        if self.steering_lane_readout is not None:
            steering_context = self.steering_features(features)
            steering = self.head[2](self.head[1](self.head[0](steering_context)))[:, :1]
        excess = (speed.reshape(-1, 1) - 1.).clamp_min(0.)
        pedals = logits[:, 1:] + self.pedal_speed(excess)
        if self.pedal_hazard is not None:
            correction = self.pedal_hazard(features[:, self.hazard_inputs])
            pedals = pedals + torch.cat((correction, -correction), dim=1)
        return torch.cat((steering, pedals), dim=1)

    def recovery_features(self, features, speed, pedal_logits):
        context = features[:, self.recovery_context_start:self.base_feature_count]
        return torch.cat((context, speed.reshape(-1, 1), pedal_logits), dim=1)

    def actions(self, features, speed):
        if self.pedal_speed is None:
            return self.head(features)
        logits = self.speed_adjusted_logits(features, speed)
        if self.pedal_recovery is not None:
            recovery = self.recovery_features(features, speed, logits[:, 1:])
            correction = self.pedal_recovery(recovery)
            if self.crossing_lane is not None:
                end = -3 if self.steering_lane_readout is not None else None
                _, lane_correction = self.crossing_lane.estimates(features[:, self.base_feature_count:end], recovery)
                correction = correction + lane_correction.unsqueeze(1)
            logits = logits + torch.cat((torch.zeros_like(correction), correction, -correction), dim=1)
        action = self.head[3](logits)
        return self.head[4](action) if self.steering_limit != 1. else action

    def forward(self, geometry, semantics, speed, motion=None, brake_history=None, *, steering_angle_deg=None,
                road_features=None, regenerative_decel_mps2=None, lane_pose=None, pedestrian_support=None):
        features = self.input_features(geometry, semantics, speed, motion, brake_history,
                                       steering_angle_deg=steering_angle_deg, road_features=road_features,
                                       regenerative_decel_mps2=regenerative_decel_mps2, lane_pose=lane_pose,
                                       pedestrian_support=pedestrian_support)
        return self.actions(features, speed)


def decode_pedals(action, *, signed=False):
    if not signed:
        return torch.cat((action[..., :1], action[..., 1:].clamp(0, 1)), dim=-1)
    longitudinal = action[..., 1] - action[..., 2]
    # The neutral region leaves both pedals released so the vehicle can regenerate.
    throttle = (longitudinal - 0.05).clamp(0, 1)
    brake = (-longitudinal - 0.05).clamp(0, 1)
    return torch.stack((action[..., 0], throttle, brake), dim=-1)


def recent_brake_pressure(recent, peak, elapsed):
    return max(peak, recent * exp(-elapsed / 1.4))


@dataclass(frozen=True)
class ReconstructedScene:
    """Camera-free observation in ego coordinates for one sensor exposure."""

    geometry: torch.Tensor
    semantics: torch.Tensor
    pedestrian_support: torch.Tensor | None
    lane_pose: tuple[float, float, float] | None


class SemanticDriver:
    def __init__(self, checkpoint, device, *, load_perception=True):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["metadata"] != semantic_metadata():
            raise ValueError("Semantic checkpoint does not match the camera rig, grid, or class ordering.")
        depth_refinement = payload.get("depth_refinement")
        pedestrian_surfaces = payload.get("pedestrian_surfaces")
        label_residual = payload.get("pedestrian_label_residual")
        centerline_surfaces = payload.get("centerline_surfaces")
        foreground_surfaces = payload.get("foreground_surfaces")
        obstacle_surfaces = payload.get("obstacle_surfaces")
        obstacle_voxel_fusion = payload.get("obstacle_voxel_fusion")
        pedal_decoding = payload.get("pedal_decoding")
        pedal_speed_context = payload.get("pedal_speed_context")
        pedal_hazard_context = payload.get("pedal_hazard_context")
        pedal_recovery_context = payload.get("pedal_recovery_context")
        crossing_lane_context = payload.get("crossing_lane_context")
        policy_context = payload.get("policy_context")
        motion_context = payload.get("motion_context")
        yield_history = payload.get("yield_history")
        steering_context = payload.get("steering_context")
        road_context = payload.get("road_context")
        regen_context = payload.get("regen_context")
        lane_pose_context = payload.get("lane_pose_context")
        steering_lane_readout = payload.get("steering_lane_readout")
        voxel_lane = lane_pose_context == VOXEL_LANE_CONTEXT
        self.voxel_ground_projection = payload.get("voxel_ground_projection", False)
        steering_limit = payload.get("steering_limit", 1.0)
        lane_steering = payload.get("lane_steering")
        if lane_steering not in (None, LANE_STEERING, LANE_BOUNDARIES, EGO_LANE_BOUNDARIES):
            raise ValueError("Unrecognized camera lane steering format.")
        if (depth_refinement not in (None, DEPTH_REFINEMENT, CONTEXT_DEPTH_REFINEMENT)
                or pedestrian_surfaces not in (None, PEDESTRIAN_SURFACES)
                or label_residual not in (None, PEDESTRIAN_LABEL_RESIDUAL) or (label_residual and not pedestrian_surfaces)
                or centerline_surfaces not in (None, CENTERLINE_SURFACES)
                or (centerline_surfaces and not self.voxel_ground_projection)
                or foreground_surfaces not in (None, FOREGROUND_SURFACES)
                or obstacle_surfaces not in (None, OBSTACLE_SURFACES)
                or obstacle_voxel_fusion not in (None, OBSTACLE_VOXEL_FUSION, ADAPTIVE_OBSTACLE_FUSION,
                                                 VERIFIED_OBSTACLE_FUSION, CONTEXTUAL_OBSTACLE_FUSION)
                or (obstacle_voxel_fusion and not obstacle_surfaces)
                or pedal_decoding not in (None, PEDAL_DECODING)
                or pedal_speed_context not in (None, PEDAL_SPEED_CONTEXT)
                or (pedal_speed_context and not (pedal_decoding and voxel_lane))
                or pedal_hazard_context not in (None, PEDAL_HAZARD_CONTEXT)
                or (pedal_hazard_context and not (pedal_speed_context and policy_context and motion_context))
                or pedal_recovery_context not in (None, PEDAL_RECOVERY_CONTEXT, PEDAL_RECOVERY_BLEND,
                                                  PEDAL_RECOVERY_REPAIR, PEDAL_RECOVERY_CROSSING, PEDAL_RECOVERY_PHASE)
                or (pedal_recovery_context and not (pedal_hazard_context and yield_history and regen_context and voxel_lane))
                or crossing_lane_context not in (None, CROSSING_LANE_CONTEXT)
                or (crossing_lane_context and pedal_recovery_context != PEDAL_RECOVERY_PHASE)
                or policy_context not in (None, CORRIDOR_CONTEXT) or motion_context not in (None, MOTION_CONTEXT)
                or steering_context not in (None, STEERING_CONTEXT)
                or road_context not in (None, ROAD_CONTEXT) or (road_context and (not steering_context or lane_steering))
                or regen_context not in (None, REGEN_CONTEXT) or (regen_context and not steering_context)
                or lane_pose_context not in (None, LANE_POSE_CONTEXT, VOXEL_LANE_CONTEXT)
                or (lane_pose_context and (lane_steering or not steering_context or not regen_context))
                or steering_lane_readout not in (None, STEERING_LANE_READOUT)
                or (steering_lane_readout and not (voxel_lane and pedal_speed_context))
                or self.voxel_ground_projection not in (True, False, "soft")
                or (self.voxel_ground_projection and not (voxel_lane and motion_context))
                or not 0 < steering_limit <= 1.0 or (steering_limit != 1.0 and not lane_pose_context)
                or yield_history not in (None, YIELD_HISTORY) or (yield_history and not (motion_context and pedal_decoding))):
            raise ValueError("Unrecognized semantic depth refinement or pedal policy format.")
        if not load_perception and (lane_steering or road_context):
            raise ValueError("This checkpoint uses legacy camera steering or road-surface features.")
        self.device = torch.device(device)
        self.scene = None
        if load_perception:
            self.scene = SemanticWorld(refine_depth=depth_refinement is not None,
                                       contextual_depth=depth_refinement == CONTEXT_DEPTH_REFINEMENT,
                                       pedestrian_surfaces=pedestrian_surfaces is not None,
                                       refine_pedestrian_labels=label_residual is not None,
                                       centerline_surfaces=centerline_surfaces is not None,
                                       foreground_surfaces=foreground_surfaces is not None,
                                       obstacle_surfaces=obstacle_surfaces is not None,
                                       obstacle_voxel_fusion=obstacle_voxel_fusion).to(self.device).eval()
            self.scene.load_state_dict(payload["scene"])
            if self.scene.foreground is not None and not self.scene.foreground.enabled.any():
                raise ValueError("Foreground calibration must enable at least one class.")
            if self.scene.obstacles is not None and self.scene.obstacles.classes() != (OBSTACLE,):
                raise ValueError("Obstacle calibration must select the obstacle class.")
            fusion = self.scene.obstacle_fusion
            if fusion is not None and (not 0 <= float(fusion.retention) <= 1
                                       or not isfinite(float(fusion.bias_offset))
                                       or not isfinite(float(fusion.gate_bias))):
                raise ValueError("Obstacle fusion requires finite biases and a blend weight in [0, 1].")
            if self.scene.centerlines is not None:
                centerlines = self.scene.centerlines
                if not centerlines.views.any() or not 0 < float(centerlines.confidence) <= 1:
                    raise ValueError("Invalid centerline camera views or confidence in the checkpoint.")
        self.policy = SemanticPedalPolicy(corridor_context=policy_context is not None,
                                          motion_context=motion_context is not None,
                                          yield_history=yield_history is not None,
                                          steering_context=steering_context is not None,
                                          road_context=road_context is not None,
                                          regen_context=regen_context is not None,
                                          lane_pose_context=lane_pose_context is not None,
                                          voxel_lane_context=voxel_lane,
                                          steering_limit=steering_limit,
                                          pedal_speed_context=pedal_speed_context is not None,
                                          pedal_hazard_context=pedal_hazard_context is not None,
                                          pedal_recovery_context=pedal_recovery_context is not None,
                                          pedal_recovery_blend=pedal_recovery_context in (
                                              PEDAL_RECOVERY_BLEND, PEDAL_RECOVERY_REPAIR, PEDAL_RECOVERY_CROSSING,
                                              PEDAL_RECOVERY_PHASE),
                                          pedal_recovery_repair=pedal_recovery_context in (
                                              PEDAL_RECOVERY_REPAIR, PEDAL_RECOVERY_CROSSING, PEDAL_RECOVERY_PHASE),
                                          pedal_recovery_crossing=pedal_recovery_context == PEDAL_RECOVERY_CROSSING,
                                          pedal_recovery_phase=pedal_recovery_context == PEDAL_RECOVERY_PHASE,
                                          crossing_lane_context=crossing_lane_context is not None,
                                          steering_lane_readout=steering_lane_readout is not None,
                                          ).to(self.device).eval()
        self.signed_pedals = pedal_decoding is not None
        self.policy.load_state_dict(payload["policy"])
        self.lane_model = None
        self.lane_tracker = None
        self.lane_geometry = (LaneBoundaryTracker(require_ego_in_lane=True)
                              if lane_pose_context == LANE_POSE_CONTEXT and load_perception else None)
        self.road_encoder = None
        if lane_steering == LANE_STEERING:
            self.lane_projection = LaneProjection()
            self.lane_model = LaneAngleModel().to(self.device).eval()
            self.lane_model.load_state_dict(payload["lane_angle"])
        elif lane_steering in (LANE_BOUNDARIES, EGO_LANE_BOUNDARIES):
            self.lane_tracker = LaneBoundaryTracker(require_ego_in_lane=lane_steering == EGO_LANE_BOUNDARIES)
        if road_context:
            self.lane_projection = LaneProjection()
            self.road_encoder = LaneAngleModel().features.to(self.device).eval()
            self.road_encoder.load_state_dict(payload["road_encoder"])
        self.reset()

    def reset(self, *, previous_brake=0.0):
        """Start an independent driving episode."""
        if not 0 <= previous_brake <= 1:
            raise ValueError("Prior brake input must be between zero and one.")
        self.prior_capture = None
        self.camera_steering = None
        self.road_features = None
        if self.lane_tracker is not None:
            self.lane_tracker.reset()
        if self.lane_geometry is not None:
            self.lane_geometry.reset()
        self.lane_pose = (0.0, 0.0, 0.0) if self._uses_external_lane_pose else None
        self.motion_features = None
        self.brake_history = (torch.full((1, YIELD_FEATURE_COUNT), float(previous_brake), device=self.device)
                              if self.policy.yield_history else None)
        self.last_brake = float(previous_brake)
        self.interval_peak_brake = self.last_brake
        self.recent_brake = self.last_brake

    def _update_motion(self, support, speed, time_s):
        if time_s is None or not isfinite(time_s):
            raise ValueError("Motion-enabled observations require a timestamp.")
        long_gap = False
        if self.prior_capture is None:
            self.motion_features = pedestrian_motion_features(support)
        else:
            earlier, previous_time, previous_speed = self.prior_capture
            elapsed = time_s - previous_time
            if elapsed <= 0:
                raise ValueError("Observation timestamps must strictly increase within an episode.")
            long_gap = elapsed > 1.5
            if long_gap:
                self.motion_features = pedestrian_motion_features(support)
            else:
                travelled = MAX_SPEED * (float(speed) + previous_speed) * elapsed / 2
                self.motion_features = pedestrian_motion_features(
                    support, earlier, elapsed_s=support.new_tensor([elapsed], dtype=torch.float32),
                    travel_m=support.new_tensor([travelled], dtype=torch.float32),
                )
            if self.policy.yield_history:
                self.recent_brake = recent_brake_pressure(self.recent_brake, self.interval_peak_brake, elapsed)
                self.brake_history[0, 0] = self.last_brake
                self.brake_history[0, 1] = self.recent_brake
                self.interval_peak_brake = 0.0
        self.prior_capture = (support, time_s, float(speed))
        return long_gap

    @torch.inference_mode()
    def observe(self, camera, speed, *, time_s=None):
        """Reconstruct a camera exposure and update its temporal features."""
        if self.scene is None:
            raise ValueError("Enable camera perception to observe RGB images.")
        images = torch.as_tensor(camera, device=self.device).unsqueeze(0)
        if self.policy.motion_context:
            depth, probabilities = self.scene.surfaces(images)
            geometry = self.scene.depth.reconstruct(depth)
            semantics = self.scene.surface_semantics(images, depth, probabilities,
                                                     ground=self.voxel_ground_projection, geometry=geometry)
            support = self.scene.pedestrian_support(depth, probabilities)
            if self._update_motion(support, speed, time_s):
                if self.lane_tracker is not None:
                    self.lane_tracker.reset()
                if self.lane_geometry is not None:
                    self.lane_geometry.reset()
        else:
            geometry, semantics = self.scene(images)
        if self.lane_model is not None:
            ground = torch.as_tensor(self.lane_projection(images[0].cpu().numpy()), device=self.device).unsqueeze(0)
            self.camera_steering = route_steering(float(self.lane_model(ground)[0]))
        elif self.lane_tracker is not None:
            angle = self.lane_tracker(images[0].cpu().numpy())
            self.camera_steering = None if angle is None else route_steering(angle)
        if self.lane_geometry is not None:
            self.lane_geometry.update(images[0].cpu().numpy())
            self.lane_pose = self.lane_geometry.pose
        if self.road_encoder is not None:
            ground = torch.as_tensor(self.lane_projection(images[0].cpu().numpy()), device=self.device).unsqueeze(0)
            self.road_features = encode_road_surface(self.road_encoder, ground)
        return geometry[0], semantics[0]

    @property
    def _uses_external_lane_pose(self):
        return self.policy.lane_pose_context and self.policy.voxel_lane is None

    def _check_reconstructed_input(self):
        if self.lane_model is not None or self.lane_tracker is not None or self.road_encoder is not None:
            raise ValueError("This checkpoint uses legacy camera steering or road-surface features.")

    def reconstructed_scene(self, geometry, semantics):
        """Collect the per-exposure products of the most recent camera observation."""
        self._check_reconstructed_input()
        if self.policy.motion_context and self.prior_capture is None:
            raise ValueError("Observe the camera exposure before collecting its scene.")
        support = self.prior_capture[0][0] if self.prior_capture is not None else None
        return ReconstructedScene(geometry, semantics, support, self.lane_pose)

    @torch.inference_mode()
    def observe_reconstructed(self, observation, speed, *, time_s=None):
        """Update temporal inputs using a reconstructed scene and vehicle speed."""
        self._check_reconstructed_input()
        support, lane_pose = observation.pedestrian_support, observation.lane_pose
        if (support is not None) != self.policy.motion_context or (lane_pose is not None) != self._uses_external_lane_pose:
            raise ValueError("The reconstructed scene is missing or has extra policy observations.")
        if support is not None:
            self._update_motion(support.to(self.device).unsqueeze(0), speed, time_s)
        self.lane_pose = lane_pose
        return observation.geometry.to(self.device), observation.semantics.to(self.device)

    def __call__(self, camera, speed, *, time_s=None, steering_angle_deg=None, regenerative_decel_mps2=None):
        geometry, semantics = self.observe(camera, speed, time_s=time_s)
        action = self.control(geometry, semantics, speed, steering_angle_deg=steering_angle_deg,
                              regenerative_decel_mps2=regenerative_decel_mps2)
        return action, geometry, semantics

    def observed_speed(self, navigation_speed, measured_speed_mps):
        """Use the vehicle measurement where the legacy navigation value saturates."""
        if self.policy.pedal_speed is None or measured_speed_mps is None or measured_speed_mps <= MAX_SPEED:
            return float(navigation_speed)
        return float(measured_speed_mps) / MAX_SPEED

    @torch.inference_mode()
    def policy_features(self, geometry, semantics, speed, *, steering_angle_deg=None, regenerative_decel_mps2=None):
        velocity = torch.tensor([speed], dtype=torch.float32, device=self.device)
        angle = None
        if self.policy.steering_context:
            if steering_angle_deg is None or not isfinite(steering_angle_deg):
                raise ValueError("This driving policy requires a finite measured front wheel angle in degrees.")
            angle = velocity.new_tensor([steering_angle_deg])
        regen = None
        if self.policy.regen_context:
            if regenerative_decel_mps2 is None or not 0 <= regenerative_decel_mps2 <= REGEN_DECEL_MPS2 + 1e-6:
                raise ValueError("This driving policy requires valid applied regenerative deceleration in m/s².")
            regen = velocity.new_tensor([regenerative_decel_mps2])
        lane_pose = velocity.new_tensor([self.lane_pose]) if self.lane_pose is not None else None
        support = self.prior_capture[0] if self.prior_capture is not None else None
        return self.policy.input_features(geometry.unsqueeze(0), semantics.unsqueeze(0), velocity,
                                          self.motion_features, self.brake_history, steering_angle_deg=angle,
                                          road_features=self.road_features, regenerative_decel_mps2=regen,
                                          lane_pose=lane_pose, pedestrian_support=support)

    @torch.inference_mode()
    def control(self, geometry, semantics, speed, *, steering_angle_deg=None, regenerative_decel_mps2=None):
        features = self.policy_features(geometry, semantics, speed, steering_angle_deg=steering_angle_deg,
                                        regenerative_decel_mps2=regenerative_decel_mps2)
        action = self.policy.actions(features, features.new_tensor([speed]))[0]
        result = decode_pedals(action, signed=self.signed_pedals).cpu().numpy()
        if self.camera_steering is not None:
            result[0] = self.camera_steering
        self.remember_action(result)
        return result

    def remember_action(self, action):
        if self.policy.yield_history:
            self.last_brake = float(action[2])
            self.interval_peak_brake = max(self.interval_peak_brake, self.last_brake)


class PredictedDepthDataset(Dataset):
    def __init__(self, source, scene, batch, device):
        self.source = source
        scene.depth.eval()
        with torch.no_grad():
            self.depth = torch.cat([
                scene.depth.log_depth(images.to(device)).exp().to(device="cpu", dtype=torch.float16)
                for images, *_ in DataLoader(source, batch_size=batch)
            ])

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        return (*self.source[index], self.depth[index])


def _class_weights(data):
    counts = torch.zeros(CLASS_COUNT, dtype=torch.int64)
    for _, _, labels, _, _ in DataLoader(data, batch_size=16):
        counts += torch.bincount(labels[labels != IGNORE].long(), minlength=CLASS_COUNT)
    weights = (counts.sum() / counts.clamp_min(1)).float().sqrt().clamp(max=160)
    weights[counts == 0] = 0
    return counts.tolist(), weights


def _class_report(confusion, voxel_counts):
    truth = confusion.sum(1)
    predictions = confusion.sum(0)
    overlaps = confusion.diag()
    return {
        label: {
            "reference_pixels": int(truth[i]), "predicted_pixels": int(predictions[i]),
            "pixel_iou": float(overlaps[i] / (truth[i] + predictions[i] - overlaps[i]).clamp_min(1)) if truth[i] else None,
            "pixel_recall": float(overlaps[i] / truth[i]) if truth[i] else None,
            "reference_voxels": int(voxel_counts[i, 0]),
            "predicted_voxels": int(voxel_counts[i, 1]),
            "voxel_iou": float(voxel_counts[i, 2] / voxel_counts[i, 3].clamp_min(1)) if voxel_counts[i, 0] else None,
        }
        for i, label in enumerate(CLASSES)
    }


def _semantic_epoch(scene, loader, device, weights, optimizer=None, voxel_metrics=False):
    scene.train(optimizer is not None)
    scene.depth.eval()
    frames, loss_sum = 0, 0.0
    confusion = torch.zeros((CLASS_COUNT, CLASS_COUNT), dtype=torch.int64)
    voxel_counts = torch.zeros((CLASS_COUNT, 4), dtype=torch.int64)
    for images, reference_depth, target, _, _, predicted_depth in loader:
        images = images.to(device)
        target = target.to(device=device, dtype=torch.long)
        depth = predicted_depth.to(device=device, dtype=torch.float32)
        with torch.set_grad_enabled(optimizer is not None):
            if optimizer is not None:
                # Sample ordinary views while retaining the views that contain sparse supervised classes.
                present = (target >= CENTERLINE) & (target != IGNORE)
                views = present.flatten(2).any(dim=2) | (torch.rand_like(target[:, :, 0, 0], dtype=torch.float32) < 0.32)
                views &= (target != IGNORE).flatten(2).any(dim=2)
                if not views.any():
                    views = (target != IGNORE).flatten(2).any(dim=2)
                logits = scene.classify(images, depth, views)
                supervised = target[views]
            else:
                logits = scene.classify(images, depth)
                supervised = target.flatten(0, 1)
                logits = logits.flatten(0, 1)
            loss = F.cross_entropy(logits, supervised, weight=weights, ignore_index=IGNORE)
            if optimizer is not None:
                # A small number of actors and painted lines should still provide a learning signal.
                errors = []
                for label in range(LANE_LINE, CLASS_COUNT):
                    mask = supervised == label
                    if mask.any():
                        errors.append(F.cross_entropy(logits.movedim(1, -1)[mask], supervised[mask]))
                if errors:
                    loss = loss + 0.40 * torch.stack(errors).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        frames += len(images)
        loss_sum += loss.item() * len(images)
        if optimizer is None:
            with torch.no_grad():
                predicted = logits.argmax(dim=1).unflatten(0, target.shape[:2])
                valid = target != IGNORE
                pairs = target[valid] * CLASS_COUNT + predicted[valid]
                confusion += torch.bincount(pairs, minlength=CLASS_COUNT**2).reshape_as(confusion).cpu()
                if voxel_metrics:
                    truth_depth = reference_depth.to(device=device, dtype=torch.float32) / 100
                    truth_grid = scene.project(truth_depth.masked_fill(~valid, MAX_DEPTH_METERS),
                                               target.masked_fill(~valid, 0)) > 0
                    inferred_grid = scene.project(depth.masked_fill(~valid, MAX_DEPTH_METERS), predicted) > 0
                    for index, mask in enumerate((truth_grid, inferred_grid, truth_grid & inferred_grid, truth_grid | inferred_grid)):
                        voxel_counts[:, index] += mask.sum(dim=(0, 2, 3, 4)).cpu()
    report = {"frames": frames, "loss": loss_sum / frames}
    if optimizer is None:
        report["classes"] = _class_report(confusion, voxel_counts)
    return report


def _braking_examples(scene, reference_depth, labels, actions):
    depth = reference_depth.to(scene.depth.rays.device, dtype=torch.float32) / 100
    labels = labels.to(depth.device)
    points = scene.depth.origins + scene.depth.rays * depth.unsqueeze(-1)
    forward, lateral, _ = points.unbind(-1)
    actor = (labels == VEHICLE) | (labels == PEDESTRIAN) | (labels == OBSTACLE)
    in_path = actor & (lateral.abs() <= 1.35) & (forward >= 2.6) & (forward <= 10.0)
    closest = forward.masked_fill(~in_path, 100).flatten(1).kthvalue(4, dim=1).values.cpu()
    rows = torch.where(closest <= 10)[0]
    speed = 5.1
    targets = actions[rows].clone()
    for index, distance in enumerate(closest[rows].tolist()):
        clearance = max(0.0, distance - 4.5)
        commands = speed_control_pedals((1.8 * clearance) ** 0.5, speed, regenerative=True)
        targets[index, 1] = commands.accelerator
        targets[index, 2] = commands.friction_brake
    return rows, torch.full((len(rows),), speed / MAX_SPEED), targets


@torch.inference_mode()
def _volume_datasets(scene, loader, device):
    scene.eval()
    samples = ([], [], [], [])
    braking = ([], [], [], [])
    for images, reference_depth, labels, nav, actions in loader:
        geometry, semantics = scene(images.to(device))
        geometry, semantics = geometry.cpu(), semantics.cpu()
        for field, value in zip(samples, (geometry, semantics, nav[:, 0], actions)):
            field.append(value)
        indices, speed, targets = _braking_examples(scene, reference_depth, labels, actions)
        if len(indices):
            for field, value in zip(braking, (geometry[indices], semantics[indices], speed, targets)):
                field.append(value)
    # Concatenation outside inference mode lets the policy retain its inputs for autograd.
    with torch.inference_mode(False):
        normal = TensorDataset(*(torch.cat(field) for field in samples))
        urgent = TensorDataset(*(torch.cat(field) for field in braking)) if braking[0] else None
        return normal, urgent


def _pedal_epoch(policy, loader, device, optimizer=None):
    policy.train(optimizer is not None)
    frames, loss_sum = 0, 0.0
    absolute = torch.zeros(3)
    counts = Counter()
    for geometry, semantic, speed, target in loader:
        target = target.to(device)
        # A released pedal has a small margin beneath the clipped physical range.
        desired = target.clone()
        desired[:, 1:] = torch.where(desired[:, 1:] == 0, -0.10, desired[:, 1:])
        with torch.set_grad_enabled(optimizer is not None):
            prediction = policy(geometry.to(device), semantic.to(device), speed.to(device))
            error = F.smooth_l1_loss(prediction, desired, reduction="none")
            brake_weight = torch.where(target[:, 2] > 0, 6.0, 2.0)
            loss = (8 * error[:, 0] + error[:, 1] + brake_weight * error[:, 2]).mean()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            physical = prediction.detach().clone()
            physical[:, 1:] = physical[:, 1:].clamp_min(0)
            absolute += (physical - target).abs().sum(dim=0).cpu()
            counts.update({
                "brake_label_frames": int((target[:, 2] > 0.05).sum()),
                "brake_prediction_frames": int((physical[:, 2] > 0.05).sum()),
                "simultaneous_pedal_frames": int(((physical[:, 1] > 0) & (physical[:, 2] > 0)).sum()),
                "brake_label_and_prediction_frames": int(((target[:, 2] > 0.05) & (physical[:, 2] > 0.05)).sum()),
            })
        frames += len(target)
        loss_sum += loss.item() * len(target)
    return {"frames": frames, "loss": loss_sum / frames, "action_mae": (absolute / frames).tolist(), **counts}


def train_semantic_world(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    train, validation = (_episode_directories(path) for path in (args.train, args.validation))
    extra_train = _episode_directories(args.label_train) if args.label_train else []
    extra_validation = _episode_directories(args.label_validation) if args.label_validation else []
    train_names = {path.name for path in train + extra_train}
    validation_names = {path.name for path in validation + extra_validation}
    if (train_names & validation_names or len(train_names) != len(train + extra_train)
            or len(validation_names) != len(validation + extra_validation)):
        raise ValueError("Train and validation must use distinct episode seeds.")
    fields = ("camera", "depth_cm", "semantic", "nav", "action")
    train_data, validation_data = (ImitationDataset(episodes, fields) for episodes in (train, validation))
    perception_train = train_data
    perception_validation = validation_data
    sampler = None
    if extra_train:
        extra_data = ImitationDataset(extra_train, fields)
        perception_train = ConcatDataset((train_data, extra_data))
        additional_weight = 0.22 * len(train_data) / len(extra_data)
        sampler = WeightedRandomSampler(
            [1.0] * len(train_data) + [additional_weight] * len(extra_data),
            int(len(train_data) * 1.20), replacement=True,
        )
    if extra_validation:
        perception_validation = ConcatDataset((validation_data, ImitationDataset(extra_validation, fields)))

    scene = SemanticWorld().to(device)
    checkpoint = torch.load(args.depth_model, map_location="cpu", weights_only=True)
    if checkpoint["world_metadata"] != world_metadata():
        raise ValueError("The initialization checkpoint has different camera calibration.")
    scene.depth.load_state_dict(checkpoint["depth"])
    policy = SemanticPedalPolicy().to(device)
    if args.initialize_from:
        previous = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
        if previous["metadata"] != semantic_metadata():
            raise ValueError("Initialization checkpoint does not match the semantic voxel format.")
        if previous.get("depth_refinement"):
            raise ValueError("Use scripts/refine-semantic-world.py --refinement-from to refit a depth-refined checkpoint.")
        scene.load_state_dict(previous["scene"])
        policy.load_state_dict(previous["policy"])
    scene.depth.requires_grad_(False)
    train_loader = DataLoader(PredictedDepthDataset(perception_train, scene, args.batch, device),
                              batch_size=args.batch, sampler=sampler, shuffle=sampler is None)
    val_loader = DataLoader(PredictedDepthDataset(perception_validation, scene, args.batch, device),
                            batch_size=args.batch)
    counts, weights = _class_weights(perception_train)
    weights = weights.to(device)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "configuration.json", {
        **semantic_metadata(), "seed": args.seed, "train_seeds": [d.name for d in train],
        "validation_seeds": [d.name for d in validation], "training_pixel_support": dict(zip(CLASSES, counts)),
        "supplemental_train_seeds": [d.name for d in extra_train],
        "supplemental_validation_seeds": [d.name for d in extra_validation],
        "depth_initialization": str(args.depth_model),
        "initialization": str(args.initialize_from) if args.initialize_from else None,
    })

    report = {"semantics": [], "policy": []}
    optimizer = torch.optim.AdamW((p for p in scene.parameters() if p.requires_grad), lr=1e-3)
    best = float("inf")
    scene_path = args.output / "scene.pt"
    for epoch in range(1, args.semantic_epochs + 1):
        row = {"epoch": epoch, "train": _semantic_epoch(scene, train_loader, device, weights, optimizer),
               "validation": _semantic_epoch(scene, val_loader, device, weights)}
        report["semantics"].append(row)
        if row["validation"]["loss"] < best:
            best = row["validation"]["loss"]
            _save_checkpoint(scene.state_dict(), scene_path)
        write_json(args.output / "training.json", report)
        print("semantics", epoch, round(row["validation"]["loss"], 5), flush=True)
    scene.load_state_dict(torch.load(scene_path, map_location=device, weights_only=True))
    report["semantic_validation"] = _semantic_epoch(scene, val_loader, device, weights, voxel_metrics=True)
    if extra_validation:
        labeled = ImitationDataset(extra_validation, fields)
        labeled_loader = DataLoader(PredictedDepthDataset(labeled, scene, args.batch, device), batch_size=args.batch)
        report["supplemental_validation"] = _semantic_epoch(scene, labeled_loader, device, weights, voxel_metrics=True)
    write_json(args.output / "training.json", report)

    training_volumes, braking_train = _volume_datasets(scene, DataLoader(train_data, batch_size=args.batch), device)
    validation_volumes, braking_val = _volume_datasets(scene, DataLoader(validation_data, batch_size=args.batch), device)
    if braking_train is not None:
        training_volumes = ConcatDataset((training_volumes, braking_train))
    train_policy = DataLoader(training_volumes, batch_size=24, shuffle=True)
    val_policy = DataLoader(validation_volumes, batch_size=24)
    brake_policy = DataLoader(braking_val, batch_size=24) if braking_val is not None else None
    report["additional_approaches"] = {
        "train": len(braking_train) if braking_train is not None else 0,
        "validation": len(braking_val) if braking_val is not None else 0,
        "speed_mps": 5.1,
    }
    optimizer = torch.optim.AdamW(policy.parameters(), lr=8e-4)
    best = float("inf")
    for epoch in range(1, args.policy_epochs + 1):
        row = {"epoch": epoch, "train": _pedal_epoch(policy, train_policy, device, optimizer),
               "validation": _pedal_epoch(policy, val_policy, device)}
        if brake_policy is not None:
            row["braking_validation"] = _pedal_epoch(policy, brake_policy, device)
        report["policy"].append(row)
        objective = row["validation"]["loss"] + 0.10 * row.get("braking_validation", {}).get("loss", 0)
        if objective < best:
            best = objective
            report["selected_policy_epoch"] = epoch
            _save_checkpoint({"metadata": semantic_metadata(), "scene": scene.state_dict(), "policy": policy.state_dict()},
                             args.output / "semantic-pedals.pt")
        write_json(args.output / "training.json", report)
        print("semantic pedal policy", row, flush=True)
