"""Staged CARLA episodes for camera-policy training and evaluation."""

from contextlib import suppress
from math import atan2, cos, degrees, hypot, radians, sin

import carla
import numpy as np

from avlab.camera_rig import CAMERA_RIGS, MODEL_Y_2025, policy_camera_names
from avlab.carla_env import CarlaEnv, DT, Route, coordinates
from avlab.lane_steering import LANE_VIEWS
from avlab.longitudinal import speed_control_pedals
from avlab.route_control import MAX_SPEED, route_steering


def planar_box_clearance(first, second, angles):
    """Return a lower bound on the distance between two horizontally projected vehicle boxes."""
    yaw = np.deg2rad(angles)
    longitudinal = np.stack((np.cos(yaw), np.sin(yaw)))
    lateral = np.stack((-np.sin(yaw), np.cos(yaw)))
    axes = np.concatenate((longitudinal, lateral), axis=1)
    a = np.asarray([(p.x, p.y) for p in first]) @ axes
    b = np.asarray([(p.x, p.y) for p in second]) @ axes
    separation = np.maximum(b.min(0) - a.max(0), a.min(0) - b.max(0))
    return float(max(0., separation.max()))


class MovingHazardEnv(CarlaEnv):
    def __init__(self, args, scenario):
        super().__init__(getattr(args, "town", "Town04"), scenario, port=args.port, horizon=800,
                         camera_rig=MODEL_Y_2025,
                         longitudinal_control="pedals", fixed_forward_gear=getattr(args, "fixed_forward_gear", False),
                         friction_force_gain=getattr(args, "friction_force_gain", None),
                         electric_conditions=getattr(args, "electric_conditions", None))
        self.event_active = False
        self.pedestrian_conflict = args.pedestrian_conflict
        self.stopped_start = args.start_stopped
        self.approach_prepare_progress = args.approach_prepare_progress
        self.lane_start = (args.lane_start_offset, args.lane_start_heading)
        self.lane_road = getattr(args, "lane_road", None)
        if self.lane_road is not None:
            warmup = args.camera_every * 2 + 3
            runway = getattr(args, "lane_runway_m", None)
            if runway is None:
                self.lane_road_min_length = args.approach_prepare_progress + (warmup + args.event_ticks) * DT * MAX_SPEED + 3
            else:
                self.lane_road_min_length = args.approach_prepare_progress + warmup * DT * MAX_SPEED + runway + 3
        self.preparation_brake = False
        if self.pedestrian_conflict:
            self.pedestrian_spawn_offset_m = 0.35 if self.stopped_start else 2.35
        self.pedestrian_pause_tick = None
        self.pedestrian_release_ticks = (None if args.pedestrian_release_delay is None
                                         else round(args.pedestrian_release_delay / DT))
        lead_release_delay = getattr(args, "lead_release_delay", None)
        self.lead_release_ticks = None if lead_release_delay is None else round(lead_release_delay / DT)
        self.lead_cruise_speed_mps = getattr(args, "lead_cruise_speed", 4.0)
        self.lead_event_brake = getattr(args, "lead_event_brake", 1.0)
        self.lead_stop_tick = None
        self.lead_released = False
        self.capture_only_rendering = args.capture_only_rendering
        self.fixed_camera_exposure = getattr(args, "fixed_camera_exposure", False)
        self.setting_ticks = 0
        self.live_camera_every = args.camera_every
        self.mounts = tuple(mount for mount in CAMERA_RIGS[MODEL_Y_2025] if mount.exterior)
        self.policy_cameras = policy_camera_names(MODEL_Y_2025)
        self.frame_timeout = self.rpc_timeout

    def _episode_routes(self):
        if self.lane_road is None:
            yield from super()._episode_routes()
            return
        road_id, lane_id = self.lane_road
        sites = [waypoint for waypoint in self.map.generate_waypoints(2.)
                 if (waypoint.road_id, waypoint.lane_id) == (road_id, lane_id) and not waypoint.is_junction]
        suitable = False
        for site in sorted(sites, key=lambda wp: wp.s, reverse=lane_id > 0):
            points = [site]
            for _ in range(50):
                options = [wp for wp in points[-1].next(2.)
                           if (wp.road_id, wp.lane_id) == (road_id, lane_id) and not wp.is_junction]
                if len(options) != 1:
                    break
                points.append(options[0])
            if len(points) < 2:
                continue
            route = Route(points)
            if route.distances[-1] < self.lane_road_min_length:
                continue
            spawn = site.transform
            spawn.location.z += .40
            suitable = True
            yield spawn, route
        if not suitable:
            raise ValueError(f"{self.map.name} road {road_id}, lane {lane_id} needs a continuous "
                             f"{self.lane_road_min_length:.1f} m segment for this trial.")

    def _move_hazard(self):
        if self.hazard is None:
            return
        if self.current_scenario == "pedestrian":
            if self.event_active:
                if self.pedestrian_conflict and self.pedestrian_pause_tick is None:
                    _, lateral, _ = self.route.project(self.hazard.get_location())
                    if lateral <= 0.45:
                        self.pedestrian_pause_tick = self.steps
                paused = (self.pedestrian_pause_tick is not None and
                          (self.pedestrian_release_ticks is None or
                           self.steps - self.pedestrian_pause_tick < self.pedestrian_release_ticks))
                speed = 0.0 if paused else 1.5
                self.hazard.apply_control(carla.WalkerControl(direction=self.crossing_direction, speed=speed))
            return
        if self.current_scenario != "lead":
            return
        transform = self.hazard.get_transform()
        position, _, _ = self.route.project(transform.location)
        forward = self.route.waypoint(position + 6).transform.location
        offset = coordinates(forward) - coordinates(transform.location)
        yaw = radians(transform.rotation.yaw)
        steer = atan2(cos(yaw) * offset[1] - sin(yaw) * offset[0], cos(yaw) * offset[0] + sin(yaw) * offset[1])
        velocity = self.hazard.get_velocity()
        speed = hypot(velocity.x, velocity.y)
        if self.event_active and self.lead_release_ticks is not None:
            if self.lead_stop_tick is None and speed < .25:
                self.lead_stop_tick = self.steps
            if self.lead_stop_tick is not None:
                self.lead_released = self.steps - self.lead_stop_tick >= self.lead_release_ticks
        braking = self.event_active and not self.lead_released
        error = self.lead_cruise_speed_mps - speed
        control = carla.VehicleControl(
            steer=float(np.clip(steer, -0.7, 0.7)),
            throttle=0.0 if braking else float(np.clip(error * 0.35, 0, 0.7)),
            brake=self.lead_event_brake if braking else float(np.clip(-error, 0, 1)),
        )
        self.hazard.apply_control(control)

    def cruising(self):
        commands = speed_control_pedals(MAX_SPEED, self.state["speed"], regenerative=True)
        return [route_steering(self.state["angle"]), commands.accelerator, commands.friction_brake]

    def advance_preparation(self):
        action = [route_steering(self.state["angle"]), 0., 1.] if self.preparation_brake else self.cruising()
        _, _, done, truncated, info = self.step(action)
        if done or truncated:
            raise RuntimeError(f"Scenario ended before the event: {info['outcome']}")
        return info["frame"]

    def prepare(self, seed):
        if self.camera_enabled:
            self.camera_enabled = False
            settings = self.world.get_settings()
            settings.no_rendering_mode = True
            self.world.apply_settings(settings)
        self.event_active = False
        self.preparation_brake = False
        self.pedestrian_pause_tick = None
        self.lead_stop_tick = None
        self.lead_released = False
        self.setting_ticks = 0
        self.reset(seed=seed)
        threshold = (13.8 if self.current_scenario == "lead" else 40.0 if self.stopped_start
                     else self.approach_prepare_progress)
        for _ in range(440):
            if self.current_scenario == "lead":
                reached = self.state["hazard_gap"] <= threshold
            else:
                reached = self.state["progress"] >= threshold
            if reached:
                if self.stopped_start:
                    self.preparation_brake = True
                    for _ in range(50):
                        self.advance_preparation()
                        if self.state["speed"] < 0.05:
                            return
                    raise RuntimeError("The scripted preparation did not stop the vehicle.")
                return
            self.advance_preparation()
        raise RuntimeError(f"Unable to reach the event staging point for {self.current_scenario}.")

    def begin_live_images(self):
        self.camera_every = self.live_camera_every
        self._spawn_cameras(fixed_exposure=self.fixed_camera_exposure)
        settings = self.world.get_settings()
        settings.no_rendering_mode = False
        self.world.apply_settings(settings)
        self.state = self._read_state()
        self.progress = self.state["progress"]
        for _ in range(self.camera_every + 3):
            frame = self.advance_preparation()
        self.first_camera_packet = self.images[self.policy_cameras[0]].get(timeout=self.frame_timeout)
        offset = (self.first_camera_packet.frame - frame) % self.camera_every
        # The attached camera transforms need several physics ticks to follow a teleport.
        settle_ticks = 3 if any(self.lane_start) else 0
        while offset < settle_ticks:
            offset += self.camera_every
        for _ in range(offset - settle_ticks):
            frame = self.advance_preparation()
        if settle_ticks:
            frame = self.stage_lane_start(settle_ticks)
        self.camera_start_frame = frame
        self.last_physics_frame = frame
        self.scene_rendering = True
        self.camera_enabled = True
        observation = self._observation(frame)
        if settle_ticks:
            self.first_camera_alignment = self.check_recovery_camera_alignment()
        return observation

    def stage_lane_start(self, settle_ticks):
        lateral, heading = self.lane_start
        transform = self.ego.get_transform()
        _, current_lateral, segment = self.route.project(transform.location)
        x, y = self.route.directions[segment]
        shift = lateral - current_lateral
        transform.location.x -= float(y * shift)
        transform.location.y += float(x * shift)
        transform.rotation.yaw = degrees(atan2(y, x)) + heading
        speed = self.state["speed"]
        forward = transform.get_forward_vector()
        self.ego.set_transform(transform)
        self.ego.set_target_velocity(carla.Vector3D(x=speed * forward.x, y=speed * forward.y, z=speed * forward.z))
        self.ego.set_target_angular_velocity(carla.Vector3D())
        for _ in range(settle_ticks):
            _, accelerator, brake = self.cruising()
            _, _, terminated, truncated, info = self.step([0.0, accelerator, brake])
            if terminated or truncated:
                raise RuntimeError(f"Scenario ended while staging recovery: {info['outcome']}")
        _, measured_lateral, segment = self.route.project(self.ego.get_location())
        x, y = self.route.directions[segment]
        measured_heading = (self.ego.get_transform().rotation.yaw - degrees(atan2(y, x)) + 180) % 360 - 180
        if abs(measured_lateral - lateral) > 0.12 or abs(measured_heading - heading) > 2:
            raise RuntimeError(f"Could not stage recovery pose: {measured_lateral:.3f} m, {measured_heading:.2f} degrees.")
        self.staged_lane_heading = measured_heading
        return info["frame"]

    def check_recovery_camera_alignment(self):
        transform = self.ego.get_transform()
        matrix = np.asarray(transform.get_matrix())
        alignment = {}
        for mount in self.mounts:
            if mount.name not in LANE_VIEWS:
                continue
            image = self.camera_transforms[mount.name]
            expected = (matrix @ [mount.x, mount.y, mount.z, 1.0])[:3]
            actual = [image.location.x, image.location.y, image.location.z]
            position_error = float(np.linalg.norm(expected - actual))
            yaw_error = abs((image.rotation.yaw - transform.rotation.yaw - mount.yaw + 180) % 360 - 180)
            if position_error > 0.30 or yaw_error > 1:
                raise RuntimeError(f"Staged {mount.name} pose did not reach the camera: {position_error:.3f} m, {yaw_error:.2f} degrees.")
            alignment[mount.name] = {"position_error_m": position_error, "yaw_error_deg": yaw_error}
        return alignment

    def _tick_world(self):
        if not (self.camera_enabled and self.capture_only_rendering):
            return super()._tick_world()
        next_frame = self.last_physics_frame + 1
        phase = (next_frame - self.camera_start_frame) % self.camera_every
        # Give the renderer two ticks to resume before the synchronized exposure.
        expose = phase == 0 or phase >= self.camera_every - 2
        current = self.last_physics_frame
        if expose != self.scene_rendering:
            settings = self.world.get_settings()
            settings.no_rendering_mode = not expose
            self.world.apply_settings(settings)
            current = self.world.get_snapshot().frame
            self.scene_rendering = expose
            self.setting_ticks += current - self.last_physics_frame
        # Controls have already been applied by step(). Count any tick taken
        # by SetEpisodeSettings toward that step rather than advancing again.
        frame = super()._tick_world() if current == self.last_physics_frame else current
        if frame != next_frame:
            raise RuntimeError(f"Expected one physics tick ({next_frame}), received frame {frame}.")
        self.last_physics_frame = frame
        return frame

    def close(self):
        if hasattr(self, "images"):
            with suppress(RuntimeError):
                settings = self.world.get_settings()
                settings.no_rendering_mode = True
                self.world.apply_settings(settings)
        super().close()

    def hazard_measurements(self):
        ego = {"ego_speed_mps": self.state["speed"], "ego_progress_m": self.state["progress"],
               "ego_lateral_m": self.state["lateral"], "ego_route_angle_rad": self.state["angle"]}
        if self.hazard is None:
            return ego
        transform = self.hazard.get_transform()
        ego_transform = self.ego.get_transform()
        separation = transform.location - ego_transform.location
        position, lateral, _ = self.route.project(transform.location)
        velocity = self.hazard.get_velocity()
        forward = ego_transform.get_forward_vector()
        measurements = {**ego,
                        "actor_route_gap_m": position - self.state["progress"],
                        "actor_lateral_m": lateral, "actor_speed_mps": hypot(velocity.x, velocity.y),
                        "center_distance_m": separation.length(),
                        "actor_ego_forward_m": separation.dot(forward),
                        "actor_ego_lateral_m": separation.dot(ego_transform.get_right_vector())}
        if self.current_scenario == "lead":
            ego_box, lead_box = self.ego.bounding_box, self.hazard.bounding_box
            ego_vertices = ego_box.get_world_vertices(ego_transform)
            lead_vertices = lead_box.get_world_vertices(transform)
            ego_front = max(point.dot(forward) for point in ego_vertices)
            lead_rear = min(point.dot(forward) for point in lead_vertices)
            measurements["bumper_gap_m"] = lead_rear - ego_front
            measurements["planar_box_clearance_lower_bound_m"] = planar_box_clearance(
                ego_vertices, lead_vertices,
                (ego_transform.rotation.yaw + ego_box.rotation.yaw, transform.rotation.yaw + lead_box.rotation.yaw),
            )
        return measurements
