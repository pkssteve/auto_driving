"""Learning adapter for the shared CARLA simulation."""

from math import sqrt

import numpy as np

from seoul_driving_env.carla_env import (
    DT, SCENARIOS, STOP_AT, CarlaEnv as DrivingEnvironment, Route, candidate_routes,
    coordinates, metric_depth_cm, speed_action, target_speed,
)
from seoul_driving_env.longitudinal import speed_control_pedals

from avlab.route_control import route_steering, stop_speed_limit

__all__ = [
    "DT", "SCENARIOS", "STOP_AT", "CarlaEnv", "Route", "candidate_routes",
    "coordinates", "metric_depth_cm", "speed_action", "target_speed",
]


class CarlaEnv(DrivingEnvironment):
    def _make_semantic_labels(self):
        from avlab.semantic_labels import SemanticLabels

        return SemanticLabels(self.map)

    def _score_step(self, progress_gain, state, steer, outcome):
        reward = progress_gain - 0.025 * abs(state["lateral"]) - 0.025 * abs(steer - self.last_steer)
        if outcome != "running":
            reward += 12 if outcome in ("success", "safe_stop") else -20
        return reward

    def teacher_action(self):
        state = self.state
        speed = stop_speed_limit(state["stop_gap"])
        if self.hazard is not None:
            clearance = 8.0 if self.current_scenario == "lead" else 6.0
            speed = min(speed, sqrt(2.0 * max(0, state["hazard_gap"] - clearance)))
        if self.longitudinal_control == "pedals":
            pedals = speed_control_pedals(speed, abs(state["forward_speed"]), regenerative=True)
            friction = max(pedals.friction_brake, 0.25) if pedals.hand_brake else pedals.friction_brake
            return np.array([route_steering(state["angle"]), pedals.accelerator, friction], dtype=np.float32)
        return np.array([route_steering(state["angle"]), speed_action(speed)], dtype=np.float32)
