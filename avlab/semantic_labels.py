"""Translate CARLA supervision into the classes of the reconstructed scene."""

import carla
import numpy as np

from avlab.camera_rig import DEPTH_STRIDE
from avlab.surround import vehicle_rays


CLASSES = ("other", "road", "lane_line", "centerline", "vehicle", "pedestrian", "obstacle")
OTHER, ROAD, LANE_LINE, CENTERLINE, VEHICLE, PEDESTRIAN, OBSTACLE = range(len(CLASSES))


class SemanticLabels:
    def __init__(self, road_map, *, stride=DEPTH_STRIDE):
        self.map = road_map
        origins, rays = vehicle_rays(stride)
        self.origins, self.rays = origins.numpy(), rays.numpy()
        self.tag_class = np.zeros(256, dtype=np.uint8)
        tags = carla.CityObjectLabel
        for label, group in {
            ROAD: (tags.Roads,),
            LANE_LINE: (tags.RoadLines,),
            VEHICLE: (tags.Car, tags.Truck, tags.Bus, tags.Train, tags.Motorcycle, tags.Bicycle),
            PEDESTRIAN: (tags.Pedestrians, tags.Rider),
            OBSTACLE: (tags.Static, tags.Dynamic, tags.Other, tags.Fences, tags.Poles, tags.Walls, tags.GuardRail),
        }.items():
            self.tag_class[list(map(int, group))] = label

    def __call__(self, raw_tags, depth_cm, ego_transform):
        return self._labels(raw_tags, depth_cm, ego_transform, self.origins, self.rays)

    def view(self, raw_tags, depth_cm, ego_transform, camera):
        """Annotate a single synchronized exposure without padding other views."""
        return self._labels(raw_tags[None], depth_cm[None], ego_transform,
                            self.origins[camera:camera + 1], self.rays[camera:camera + 1])[0]

    def _labels(self, raw_tags, depth_cm, ego_transform, origins, rays):
        labels = self.tag_class[raw_tags]
        indices = np.where((labels == LANE_LINE) & (depth_cm < 3500))
        local = origins[indices[0], 0, 0] + rays[indices] * (depth_cm[indices] / 100)[:, None]
        matrix = np.asarray(ego_transform.get_matrix())
        world_points = local @ matrix[:3, :3].T + matrix[:3, 3]
        for camera, row, column, point in zip(*indices, world_points):
            if self._is_centerline(carla.Location(*point)):
                labels[camera, row, column] = CENTERLINE
        return labels

    def _is_centerline(self, point):
        lane = self.map.get_waypoint(point, project_to_road=True, lane_type=carla.LaneType.Driving)
        if lane is None or lane.is_junction or abs(lane.lane_id) != 1:
            return False
        opposite = self.map.get_waypoint_xodr(lane.road_id, -lane.lane_id, lane.s)
        if opposite is None or opposite.lane_type != carla.LaneType.Driving:
            return False
        left, right = lane.transform, opposite.transform
        if left.get_forward_vector().dot(right.get_forward_vector()) > -0.8:
            return False
        a, b = left.location, right.location
        if a.distance(b) > (lane.lane_width + opposite.lane_width) / 2 + 0.5:
            return False
        # Only retain markings near the shared boundary with the opposing lane.
        center = a + (b - a) * (lane.lane_width / (lane.lane_width + opposite.lane_width))
        offset = point - center
        return abs(offset.dot(left.get_right_vector())) < 0.55 and abs(offset.z) < 1.0
