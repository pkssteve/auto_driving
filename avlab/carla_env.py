import os
from collections import deque
from contextlib import suppress
from math import atan2, cos, hypot, radians, sin, sqrt
from pathlib import Path
from queue import Empty, Queue
from time import monotonic

import carla
import gymnasium as gym
import numpy as np

from avlab.camera_rig import (
    CAMERA_RIGS, DEPTH_STRIDE, IMAGE_SHAPE, MAX_DEPTH_METERS, MODEL_Y_2025,
    SINGLE_CAMERA, configure_fixed_exposure, policy_camera_names,
)
from avlab.electric_vehicle import ElectricVehicle
from avlab.longitudinal import ACTUATION_FIELDS, CONTROL_MODES, blend_pedals, speed_control_pedals
from avlab.route_control import MAX_SPEED, ROUTE_ANGLE_SCALE, STOP_GAP_SCALE, route_steering, stop_speed_limit


SCENARIOS = ("lane", "lead", "stop", "pedestrian", "obstacle")
DT = 0.05
STOP_AT = 44.0


def coordinates(location):
    return np.array((location.x, location.y), dtype=np.float64)


def target_speed(action):
    return float((np.clip(action, -1.0, 1.0) + 1.0) * MAX_SPEED / 2)


def speed_action(speed):
    return float(2 * np.clip(speed, 0, MAX_SPEED) / MAX_SPEED - 1)


def metric_depth_cm(bgra, *, stride=DEPTH_STRIDE):
    pixels = bgra[::stride, ::stride, :3].astype(np.uint32)
    # CARLA encodes linear depth over 1,000 m with R as the least significant byte.
    encoded = pixels[..., 2] + (pixels[..., 1] << 8) + (pixels[..., 0] << 16)
    centimeters = np.rint(encoded * (100_000 / (2**24 - 1)))
    return np.minimum(centimeters, round(MAX_DEPTH_METERS * 100)).astype(np.uint16)


class Route:
    def __init__(self, waypoints):
        self.waypoints = waypoints
        self.points = np.array([coordinates(wp.transform.location) for wp in waypoints])
        delta = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(delta, axis=1)
        self.directions = delta / self.lengths[:, None]
        self.distances = np.r_[0, np.cumsum(self.lengths)]

    def project(self, location):
        offsets = coordinates(location) - self.points[:-1]
        along = np.clip(np.sum(offsets * self.directions, axis=1), 0, self.lengths)
        residuals = offsets - along[:, None] * self.directions
        segment = int(np.argmin(np.sum(residuals ** 2, axis=1)))
        heading = self.directions[segment]
        lateral = heading[0] * residuals[segment, 1] - heading[1] * residuals[segment, 0]
        return float(self.distances[segment] + along[segment]), float(lateral), segment

    def waypoint(self, distance):
        index = min(int(np.searchsorted(self.distances, distance)), len(self.waypoints) - 1)
        return self.waypoints[index]


def candidate_routes(road_map, rng):
    spawn_points = road_map.get_spawn_points()
    for index in rng.permutation(len(spawn_points)):
        spawn = spawn_points[int(index)]
        start = road_map.get_waypoint(spawn.location, lane_type=carla.LaneType.Driving)
        if start is None or start.is_junction:
            continue
        waypoints = [start]
        for _ in range(50):
            current = waypoints[-1]
            options = [
                wp for wp in current.next(2.0)
                if not wp.is_junction and wp.lane_type == carla.LaneType.Driving
                and wp.transform.location.distance(current.transform.location) > 0.8
            ]
            if not options:
                break
            yaw = current.transform.rotation.yaw
            waypoints.append(min(options, key=lambda wp: abs((wp.transform.rotation.yaw - yaw + 180) % 360 - 180)))
        if len(waypoints) == 51:
            yield spawn, Route(waypoints)


class CarlaEnv(gym.Env):
    pedestrian_spawn_offset_m = 4.0

    def __init__(self, town, scenario, camera=False, host="127.0.0.1", port=2000,
                 horizon=600, randomize=False, *, camera_rig=SINGLE_CAMERA, depth_supervision=False, camera_every=1,
                 longitudinal_control="legacy", semantic_supervision=False, fixed_forward_gear=False,
                 friction_force_gain=None, electric_conditions=None):
        if scenario not in (*SCENARIOS, "mixed"):
            raise ValueError(f"Unknown scenario {scenario}")
        self.town, self.scenario, self.camera_enabled = town, scenario, camera
        self.camera_rig = camera_rig
        if depth_supervision and (not camera or camera_rig != MODEL_Y_2025):
            raise ValueError("Depth supervision requires the Model Y camera rig.")
        self.depth_supervision = depth_supervision
        if semantic_supervision and not depth_supervision:
            raise ValueError("Semantic supervision requires the synchronized depth cameras.")
        self.semantic_supervision = semantic_supervision
        if camera_every < 1:
            raise ValueError("Camera capture interval must be at least one physics tick.")
        self.camera_every = camera_every if camera else 1
        self.mounts = CAMERA_RIGS[camera_rig] if camera else ()
        self.policy_cameras = policy_camera_names(camera_rig) if camera else ()
        self.frame_timeout = float(os.environ.get("AV_CARLA_FRAME_TIMEOUT", "8")) if camera else 8.0
        if not np.isfinite(self.frame_timeout) or self.frame_timeout <= 0:
            raise ValueError("AV_CARLA_FRAME_TIMEOUT must be finite and positive.")
        camera_shape = IMAGE_SHAPE if camera_rig == SINGLE_CAMERA else (len(self.policy_cameras), *IMAGE_SHAPE)
        self.horizon = horizon
        self.randomize = randomize
        if longitudinal_control not in CONTROL_MODES:
            raise ValueError(f"Unknown longitudinal control mode {longitudinal_control}")
        if friction_force_gain is not None and (longitudinal_control != "pedals"
                                                or not np.isfinite(friction_force_gain) or friction_force_gain <= 0.):
            raise ValueError("A positive finite friction force gain requires direct pedal control.")
        self.longitudinal_control = longitudinal_control
        if electric_conditions is not None and (longitudinal_control != "pedals" or friction_force_gain is not None):
            raise ValueError("Electric dynamics require direct pedals with a single friction model.")
        self.electric_conditions = electric_conditions
        self.electric_vehicle = None
        self.friction_force_gain = friction_force_gain
        self.regenerative_decel_mps2 = 0.0
        self.drive_gearing = {"manual_gear_shift": True, "gear": 1} if fixed_forward_gear else {}
        if longitudinal_control == "pedals":
            self.action_space = gym.spaces.Box(np.array([-1, 0, 0], dtype=np.float32), 1.0, dtype=np.float32)
        else:
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = (
            gym.spaces.Dict({
                "camera": gym.spaces.Box(0, 255, camera_shape, dtype=np.uint8),
                "nav": gym.spaces.Box(-1, 1, (3,), dtype=np.float32),
            }) if camera else gym.spaces.Box(-1, 1, (5,), dtype=np.float32)
        )
        self.client = carla.Client(host, port)
        rpc_timeout = float(os.environ.get("AV_CARLA_RPC_TIMEOUT", "20"))
        if not np.isfinite(rpc_timeout) or rpc_timeout <= 0:
            raise ValueError("AV_CARLA_RPC_TIMEOUT must be finite and positive.")
        self.rpc_timeout = rpc_timeout
        self.client.set_timeout(rpc_timeout)
        cache = Path(os.environ.get("AV_CARLA_CACHE", ".runtime/carla-cache")).resolve()
        cache.mkdir(parents=True, exist_ok=True)
        if not self.client.set_files_base_folder(str(cache)):
            raise RuntimeError(f"CARLA could not use cache directory {cache}.")
        server, client = self.client.get_server_version(), self.client.get_client_version()
        if server != "0.9.15" or client != "0.9.15":
            raise RuntimeError(f"Expected CARLA 0.9.15 server and client, got {server} and {client}.")
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        if self.map.name.rsplit("/", 1)[-1] != town:
            self.world = self.client.load_world(town)
            self.map = self.world.get_map()
        self.original_settings = self.world.get_settings()
        self.original_weather = self.world.get_weather()
        self.actors = []
        self.sensors = []
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        settings.no_rendering_mode = not camera
        try:
            self.world.apply_settings(settings)
            if self.semantic_supervision:
                from avlab.semantic_labels import SemanticLabels

                self.semantic_labels = SemanticLabels(self.map)
            self.world.set_weather(carla.WeatherParameters.ClearNoon)
        except Exception:
            with suppress(RuntimeError):
                self.client.set_timeout(min(self.rpc_timeout, 3.0))
                self.world.apply_settings(self.original_settings)
            raise

    def _destroy_actors(self):
        for actor in self.sensors:
            if actor.is_alive:
                actor.stop()
        for actor in reversed(self.actors):
            if actor.is_alive:
                actor.destroy()
        self.actors.clear()
        self.sensors.clear()

    def close(self):
        self.client.set_timeout(min(self.rpc_timeout, 3.0))
        with suppress(RuntimeError):
            self.client.get_server_version()
            try:
                self._destroy_actors()
            finally:
                self.world.set_weather(self.original_weather)
                self.world.apply_settings(self.original_settings)

    def _discard_failed_episode(self):
        self.client.set_timeout(min(self.rpc_timeout, 3.0))
        try:
            with suppress(RuntimeError):
                self.client.get_server_version()
                self._destroy_actors()
        finally:
            self.client.set_timeout(self.rpc_timeout)

    def _keep(self, actor):
        self.actors.append(actor)
        return actor

    def _attach(self, blueprint, transform, callback):
        sensor = self._keep(self.world.spawn_actor(blueprint, transform, attach_to=self.ego))
        self.sensors.append(sensor)
        sensor.listen(callback)

    def _spawn_hazard(self):
        if self.current_scenario in ("lane", "stop"):
            return None
        wp = self.route.waypoint(22 if self.current_scenario == "lead" else 51)
        transform = wp.transform
        transform.location.z += 0.45
        library = self.world.get_blueprint_library()
        if self.current_scenario == "lead":
            blueprint = library.find("vehicle.audi.tt")
        elif self.current_scenario == "obstacle":
            blueprint = library.find("static.prop.streetbarrier")
        else:
            blueprint = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)[0]
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")
            right = transform.get_right_vector()
            transform.location.x += right.x * self.pedestrian_spawn_offset_m
            transform.location.y += right.y * self.pedestrian_spawn_offset_m
            self.crossing_direction = carla.Vector3D(-right.x, -right.y, 0)
        hazard = self.world.try_spawn_actor(blueprint, transform)
        return self._keep(hazard) if hazard is not None else None

    def _configure_vehicle(self):
        if not self.randomize:
            return
        physics = self.ego.get_physics_control()
        physics.mass *= float(self.np_random.uniform(0.9, 1.1))
        wheels = physics.wheels
        friction = float(self.np_random.uniform(0.85, 1.15))
        for wheel in wheels:
            wheel.tire_friction *= friction
        physics.wheels = wheels
        self.ego.apply_physics_control(physics)
        self.world.set_weather(carla.WeatherParameters(
            cloudiness=float(self.np_random.uniform(0, 70)),
            sun_altitude_angle=float(self.np_random.uniform(25, 75)),
        ))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.regenerative_decel_mps2 = 0.0
        self._destroy_actors()
        self.current_scenario = str(self.np_random.choice(SCENARIOS)) if self.scenario == "mixed" else self.scenario
        self.ego = None
        ego_blueprint = self.world.get_blueprint_library().find("vehicle.tesla.model3")
        try:
            for spawn, route in self._episode_routes():
                self.ego = self.world.try_spawn_actor(ego_blueprint, spawn)
                if self.ego is None:
                    continue
                self._keep(self.ego)
                self.route = route
                self._configure_vehicle()
                self.ego.apply_control(carla.VehicleControl(brake=1.0, **self.drive_gearing))
                self.hazard = self._spawn_hazard()
                if self.hazard is not None or self.current_scenario in ("lane", "stop"):
                    break
                # A route can fit the ego but put the other actor inside scenery.
                self._destroy_actors()
                self.ego = None
            if self.ego is None:
                raise RuntimeError(f"No unoccupied 100 m route for {self.current_scenario} in {self.town}.")
            if self.longitudinal_control != "legacy":
                self.ego_mass = self.ego.get_physics_control().mass
            self.electric_vehicle = (None if self.electric_conditions is None else
                                     ElectricVehicle(self.ego_mass, self.electric_conditions))
            self.last_light_state = None
            self.collisions = deque()
            self._attach(
                self.world.get_blueprint_library().find("sensor.other.collision"),
                carla.Transform(), self.collisions.append,
            )
            if self.camera_enabled:
                self._spawn_cameras()
            self.steps = self.stop_ticks = 0
            self.crossing_started = None
            self.last_steer = 0.0
            frame = self._warm_up()
            self.state = self._read_state()
            self.progress = self.state["progress"]
            return self._observation(frame), {"scenario": self.current_scenario}
        except Exception:
            self._discard_failed_episode()
            raise

    def _episode_routes(self):
        return candidate_routes(self.map, self.np_random)

    def _read_state(self):
        transform = self.ego.get_transform()
        progress, lateral, closest = self.route.project(transform.location)
        lookahead = self.route.waypoint(progress + 8.0).transform.location
        offset = coordinates(lookahead) - coordinates(transform.location)
        yaw = radians(transform.rotation.yaw)
        angle = atan2(cos(yaw) * offset[1] - sin(yaw) * offset[0], cos(yaw) * offset[0] + sin(yaw) * offset[1])
        tangent_x, tangent_y = self.route.directions[closest]
        heading_error = atan2(sin(yaw) * tangent_x - cos(yaw) * tangent_y,
                              cos(yaw) * tangent_x + sin(yaw) * tangent_y)
        velocity = self.ego.get_velocity()
        stop_gap = STOP_AT - progress if self.current_scenario == "stop" and self.stop_ticks < 10 else 40.0
        hazard_gap = 40.0
        half_width = self.route.waypoints[closest].lane_width / 2
        if self.hazard is not None:
            other_progress, other_lat, other_index = self.route.project(self.hazard.get_location())
            if self.current_scenario == "pedestrian":
                # The walker starts at the right and crosses to the left.
                # Release the stop when it has cleared the far side of this lane.
                crossing_half_width = self.route.waypoints[other_index].lane_width / 2
                can_intersect = -crossing_half_width - 0.8 <= other_lat <= 5.5
            else:
                can_intersect = abs(other_lat) < 2.2
            if other_progress > progress and can_intersect:
                hazard_gap = other_progress - progress
        state = {
            "progress": progress, "lateral": lateral, "angle": angle,
            "heading_error_rad": heading_error,
            "speed": hypot(velocity.x, velocity.y), "stop_gap": stop_gap,
            "hazard_gap": hazard_gap, "half_width": half_width,
        }
        if self.longitudinal_control != "legacy":
            forward = transform.get_forward_vector()
            state["forward"] = forward
            state["forward_speed"] = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
        return state

    def _spawn_cameras(self, *, fixed_exposure=False):
        self.images = {}
        self.camera_transforms = {}
        self.first_camera_packet = None
        library = self.world.get_blueprint_library()
        rgb = library.find("sensor.camera.rgb")
        rgb.set_attribute("motion_blur_intensity", "0.0")
        if fixed_exposure:
            configure_fixed_exposure(rgb)
        elif self.randomize:
            rgb.set_attribute("exposure_compensation", str(self.np_random.uniform(-0.4, 0.4)))
        depth = library.find("sensor.camera.depth") if self.depth_supervision else None
        semantic = library.find("sensor.camera.semantic_segmentation") if self.semantic_supervision else None
        for mount in self.mounts:
            transform = carla.Transform(
                carla.Location(x=mount.x, y=mount.y, z=mount.z),
                carla.Rotation(pitch=mount.pitch, yaw=mount.yaw),
            )
            sensors = [(mount.name, rgb)]
            if depth is not None and mount.exterior:
                sensors.append((f"depth:{mount.name}", depth))
                if semantic is not None:
                    sensors.append((f"semantic:{mount.name}", semantic))
            for name, blueprint in sensors:
                blueprint.set_attribute("image_size_x", str(IMAGE_SHAPE[1]))
                blueprint.set_attribute("image_size_y", str(IMAGE_SHAPE[0]))
                blueprint.set_attribute("fov", str(mount.fov))
                if self.camera_every > 1:
                    blueprint.set_attribute("sensor_tick", str(DT * self.camera_every))
                self.images[name] = Queue()
                self._attach(blueprint, transform, self.images[name].put_nowait)

    def _warm_up(self):
        interval = self.camera_every if self.camera_enabled else 1
        warmup = 4 if interval == 1 else interval + 3
        for _ in range(warmup):
            frame = self.world.tick()
        self.camera_start_frame = frame
        if interval > 1:
            name = self.policy_cameras[0]
            try:
                self.first_camera_packet = self.images[name].get(timeout=self.frame_timeout)
            except Empty as exc:
                raise RuntimeError(f"No {name} image received during camera warmup.") from exc
            # Spawning fixes all cameras to the same cadence. Align the next observation to an emitted sensor tick.
            offset = (self.first_camera_packet.frame - frame) % interval
            for _ in range(offset):
                frame = self.world.tick()
            self.camera_start_frame = frame
        return frame

    def _camera_frame(self, name, frame, deadline):
        while True:
            if name == self.policy_cameras[0] and self.first_camera_packet is not None:
                image, self.first_camera_packet = self.first_camera_packet, None
            else:
                try:
                    image = self.images[name].get(timeout=max(0, deadline - monotonic()))
                except Empty as exc:
                    raise RuntimeError(f"Missing {name} image for CARLA frame {frame}. Verify off-screen graphics.") from exc
            if image.frame == frame:
                self.camera_transforms[name] = image.transform
                return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(*IMAGE_SHAPE[:2], 4)
            if image.frame > frame:
                raise RuntimeError(f"{name} camera advanced to frame {image.frame} before expected frame {frame}.")

    def _observation(self, frame):
        state = self.state
        nav = np.clip([state["speed"] / MAX_SPEED, state["angle"] / ROUTE_ANGLE_SCALE,
                       state["stop_gap"] / STOP_GAP_SCALE], -1, 1)
        if self.camera_enabled:
            if (frame - self.camera_start_frame) % self.camera_every == 0:
                deadline = monotonic() + self.frame_timeout
                self.camera_frames = {
                    mount.name: self._camera_frame(mount.name, frame, deadline)[:, :, 2::-1].copy()
                    for mount in self.mounts
                }
                if self.depth_supervision:
                    self.depth_frames = np.stack([
                        metric_depth_cm(self._camera_frame(f"depth:{name}", frame, deadline))
                        for name in self.policy_cameras
                    ])
                if self.semantic_supervision:
                    tags = np.stack([
                        self._camera_frame(f"semantic:{name}", frame, deadline)[::DEPTH_STRIDE, ::DEPTH_STRIDE, 2]
                        for name in self.policy_cameras
                    ])
                    self.semantic_frames = self.semantic_labels(tags, self.depth_frames, self.ego.get_transform())
                self.camera_frame_id = frame
                frames = [self.camera_frames[name] for name in self.policy_cameras]
                self.camera_observation = frames[0] if self.camera_rig == SINGLE_CAMERA else np.stack(frames)
            return {"camera": self.camera_observation, "nav": nav.astype(np.float32)}
        return np.array([*nav, np.clip(state["lateral"] / 2.5, -1, 1), min(state["hazard_gap"] / 40, 1)], dtype=np.float32)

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

    def _move_hazard(self):
        if self.current_scenario == "lead":
            transform = self.hazard.get_transform()
            progress, _, _ = self.route.project(transform.location)
            ahead = self.route.waypoint(progress + 6.0).transform.location
            offset = coordinates(ahead) - coordinates(transform.location)
            yaw = radians(transform.rotation.yaw)
            steer = atan2(cos(yaw) * offset[1] - sin(yaw) * offset[0], cos(yaw) * offset[0] + sin(yaw) * offset[1])
            velocity = self.hazard.get_velocity()
            target = 0.0 if self.steps > 140 else 4.0
            error = target - hypot(velocity.x, velocity.y)
            self.hazard.apply_control(carla.VehicleControl(
                steer=float(np.clip(steer, -0.7, 0.7)),
                throttle=float(np.clip(error * 0.35, 0, 0.7)), brake=float(np.clip(-error, 0, 1)),
                hand_brake=target == 0 and abs(error) < 0.35,
            ))
        elif self.current_scenario == "pedestrian":
            if self.crossing_started is None and self.progress > 27:
                self.crossing_started = self.steps
            if self.crossing_started is not None:
                crossing = (self.steps - self.crossing_started) * DT < 6
                self.hazard.apply_control(carla.WalkerControl(
                    direction=self.crossing_direction, speed=1.5 if crossing else 0.0,
                ))

    def _tick_world(self):
        return self.world.tick()

    def front_wheel_angle_deg(self):
        """Average the signed, physical left and right front wheel angles."""
        wheels = carla.VehicleWheelLocation
        return (self.ego.get_wheel_steer_angle(wheels.FL_Wheel)
                + self.ego.get_wheel_steer_angle(wheels.FR_Wheel)) / 2

    def set_vehicle_indicators(self, signal="off", *, hazard=False):
        if self.electric_vehicle is None:
            raise RuntimeError("The electric simulation must be enabled and reset before setting indicators.")
        self.electric_vehicle.set_indicators(signal, hazard=hazard)

    def _electric_lights(self, actuation):
        lights = carla.VehicleLightState
        state = ((int(lights.LeftBlinker) if actuation.left_light else 0)
                 | (int(lights.RightBlinker) if actuation.right_light else 0)
                 | (int(lights.Brake) if actuation.brake_light else 0))
        if state != self.last_light_state:
            self.ego.set_light_state(lights(state))
            self.last_light_state = state

    def step(self, action):
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape {self.action_space.shape}, got {action.shape}.")
        if not np.isfinite(action).all():
            raise ValueError("Vehicle action must contain finite values.")
        self.steps += 1
        steer = float(np.clip(action[0], -0.75, 0.75))
        speed_mps = self.state["speed"]
        forward_speed = self.state.get("forward_speed", speed_mps)
        if self.longitudinal_control == "pedals":
            pedals = blend_pedals(action[1], action[2], abs(forward_speed), regenerative=True)
        else:
            pedals = speed_control_pedals(target_speed(action[1]), abs(forward_speed),
                                          regenerative=self.longitudinal_control == "one-pedal")
        regen = pedals.regenerative_decel_mps2 if forward_speed != 0 else 0.0
        native_brake = pedals.friction_brake
        native_throttle = pedals.accelerator
        drive_force = 0.0
        friction_decel = 0.0
        electric = self.electric_vehicle
        if electric is not None:
            actuation = electric.step(pedals, forward_speed, DT)
            regen = actuation.regenerative_decel_mps2
            friction_decel = actuation.friction_decel_mps2
            drive_force = actuation.drive_force_n
            native_throttle = 0.0
            native_brake = pedals.friction_brake * electric.brake_efficiency if abs(forward_speed) < .10 else 0.0
            self._electric_lights(actuation)
        elif self.friction_force_gain is not None:
            # Limit the combined requested force to removing the current longitudinal momentum in one tick.
            # The vehicle still receives the native tire, suspension, and collision dynamics.
            remaining = max(0., abs(forward_speed) / DT - regen)
            friction_decel = min(remaining, self.friction_force_gain * native_brake)
            native_brake = 0.0
        self.ego.apply_control(carla.VehicleControl(
            steer=steer,
            throttle=native_throttle, brake=native_brake, hand_brake=pedals.hand_brake,
            **self.drive_gearing,
        ))
        total_decel = regen + friction_decel
        if total_decel > 0 or drive_force > 0:
            forward = self.state["forward"]
            force = drive_force - self.ego_mass * total_decel * float(np.sign(forward_speed))
            self.ego.add_force(carla.Vector3D(forward.x * force, forward.y * force, forward.z * force))
        self._move_hazard()
        frame = self._tick_world()
        self.regenerative_decel_mps2 = regen
        self.state = self._read_state()
        state = self.state
        progress_gain = state["progress"] - self.progress
        self.progress = state["progress"]
        if self.current_scenario == "stop" and self.stop_ticks < 10:
            stationary_at_line = 0.6 <= state["stop_gap"] <= 4.0 and state["speed"] < 0.25
            self.stop_ticks = self.stop_ticks + 1 if stationary_at_line else 0
        obs = self._observation(frame)
        outcome = "running"
        if self.collisions:
            other_actor = self.collisions[0].other_actor.type_id
            outcome = "crash_human" if other_actor.startswith("walker.") else "collision"
        elif abs(state["lateral"]) > max(0.8, state["half_width"] + 0.1):
            outcome = "out_of_lane"
        elif self.current_scenario == "stop" and self.stop_ticks < 10 and state["stop_gap"] < 0.55:
            outcome = "stop_violation"
        elif self.current_scenario == "obstacle" and state["hazard_gap"] < 8 and state["speed"] < 0.25:
            outcome = "safe_stop"
        elif self.current_scenario == "lead" and self.steps > 160 and state["hazard_gap"] < 11 and state["speed"] < 0.25:
            outcome = "safe_stop"
        elif self.progress >= self.route.distances[-1] - 2:
            outcome = "success"
        reward = progress_gain - 0.025 * abs(state["lateral"]) - 0.025 * abs(steer - self.last_steer)
        self.last_steer = steer
        success = outcome in ("success", "safe_stop")
        terminated = outcome != "running"
        truncated = self.steps >= self.horizon and not terminated
        if terminated:
            reward += 12 if success else -20
        info = {
            "scenario": self.current_scenario, "outcome": "timeout" if truncated else outcome,
            "success": success, "frame": frame, "speed_mps": state["speed"],
            "stop_held": self.stop_ticks >= 10, "completion": self.progress / self.route.distances[-1],
            "measured_deceleration_mps2": (speed_mps - state["speed"]) / DT,
            "actuation": dict(zip(ACTUATION_FIELDS, (steer, pedals.accelerator, pedals.friction_brake,
                                                     regen, pedals.hand_brake))),
        }
        if self.friction_force_gain is not None:
            info["actuation"]["friction_force_decel_mps2"] = friction_decel
        if electric is not None:
            info["actuation"]["friction_force_decel_mps2"] = friction_decel
            info["electric_vehicle"] = electric.telemetry() | {
                "speed_mps": state["speed"], "steering_angle_deg": self.front_wheel_angle_deg(),
                "accelerator": pedals.accelerator, "friction_brake": pedals.friction_brake,
                "regenerative_decel_mps2": regen, "friction_decel_mps2": friction_decel,
                "brake_light": actuation.brake_light, "left_light": actuation.left_light,
                "right_light": actuation.right_light,
            }
        return obs, float(reward), terminated, truncated, info
