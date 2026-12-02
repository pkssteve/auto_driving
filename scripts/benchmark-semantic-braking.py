"""Measure CARLA braking after a fixed camera observation from a staged test scene."""

import argparse
from contextlib import suppress
import json
from pathlib import Path
from queue import Empty, Queue

import carla
import numpy as np
import torch

from avlab.camera_rig import CAMERA_RIGS, IMAGE_SHAPE, MODEL_Y_2025
from avlab.carla_env import CarlaEnv, DT
from avlab.longitudinal import speed_control_pedals
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED, route_steering
from avlab.semantic_labels import VEHICLE
from avlab.semantic_world import SemanticDriver
from avlab.surround import GRID_ORIGIN, VOXEL_EDGE


class StationaryLead(CarlaEnv):
    def _move_hazard(self):
        self.hazard.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))


def approach(env, seed, trigger_gap):
    env.reset(seed=seed)
    for _ in range(300):
        state = env.state
        if 0 < state["hazard_gap"] <= trigger_gap:
            return {"gap_m": state["hazard_gap"], "speed_mps": state["speed"], "progress_m": state["progress"]}
        steer = route_steering(state["angle"])
        pedals = speed_control_pedals(MAX_SPEED, state["speed"], regenerative=True)
        _, _, done, truncated, result = env.step([steer, pedals.accelerator, pedals.friction_brake])
        if done or truncated:
            raise RuntimeError(f"Approach ended before the braking trigger: {result['outcome']}")
    raise RuntimeError("Vehicle did not reach the braking trigger.")


def capture_group(env, mounts):
    library = env.world.get_blueprint_library()
    sensors = []
    try:
        for mount in mounts:
            bp = library.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(IMAGE_SHAPE[1]))
            bp.set_attribute("image_size_y", str(IMAGE_SHAPE[0]))
            bp.set_attribute("fov", str(mount.fov))
            bp.set_attribute("motion_blur_intensity", "0.0")
            bp.set_attribute("sensor_tick", "0.15")
            transform = carla.Transform(carla.Location(x=mount.x, y=mount.y, z=mount.z),
                                       carla.Rotation(pitch=mount.pitch, yaw=mount.yaw))
            actor = env.world.spawn_actor(bp, transform, attach_to=env.ego)
            queue = Queue()
            sensors.append((actor, queue))
            actor.listen(queue.put_nowait)
        for _ in range(8):
            env.world.tick()
        packets = []
        for _, queue in sensors:
            frames = {}
            while True:
                try:
                    frame = queue.get(timeout=25 if not frames else 0.25)
                except Empty:
                    break
                frames[frame.frame] = frame
            packets.append(frames)
        shared = set.intersection(*(set(stream) for stream in packets))
        if not shared:
            raise RuntimeError(f"Camera group had no shared RGB frames: {[list(s) for s in packets]}")
        frame = max(shared)
        return frame, [np.frombuffer(stream[frame].raw_data, dtype=np.uint8).reshape(*IMAGE_SHAPE[:2], 4)[:, :, 2::-1].copy()
                       for stream in packets]
    finally:
        for actor, _ in reversed(sensors):
            with suppress(RuntimeError):
                actor.stop()
                actor.destroy()


def capture(env, args):
    start = approach(env, args.seed, args.trigger_gap)
    ego = env.ego.get_transform()
    hazard = env.hazard.get_transform()
    env.ego.set_simulate_physics(False)
    env.hazard.set_simulate_physics(False)
    settings = env.world.get_settings()
    settings.no_rendering_mode = False
    env.world.apply_settings(settings)
    env.world.tick()
    mounts = tuple(mount for mount in CAMERA_RIGS[MODEL_Y_2025] if mount.exterior)
    images, frames = [], []
    for offset in range(0, len(mounts), 4):
        frame, views = capture_group(env, mounts[offset:offset + 4])
        frames.append(frame)
        images.extend(views)
        print("Captured camera group", frame, flush=True)
    assert env.ego.get_transform().location.distance(ego.location) < 0.02
    assert env.hazard.get_transform().location.distance(hazard.location) < 0.02
    settings.no_rendering_mode = True
    env.world.apply_settings(settings)
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "camera.npy", np.asarray(images), allow_pickle=False)
    write_json(args.output / "capture.json", {
        "seed": args.seed, "town": "Town04", "scenario": "stationary_lead", "initial": start,
        "trigger_gap_m": args.trigger_gap,
        "camera_group_frames": frames, "camera_names": [mount.name for mount in mounts], "actors_frozen": True,
    })


@torch.inference_mode()
def drive(env, seed, trigger_gap, image, name, driver, *, hold_ticks=1):
    start = approach(env, seed, trigger_gap)
    vision = None
    if driver is not None:
        geometry, semantic = driver.scene(torch.from_numpy(image).unsqueeze(0))
        voxels = torch.argwhere(semantic[0, VEHICLE] >= 90)
        positions = (voxels[:, [1, 2, 0]] + 0.5) * torch.tensor(VOXEL_EDGE) + torch.tensor(GRID_ORIGIN)
        forward, lateral, height = positions.unbind(1)
        central = forward[(forward > 2.5) & (forward < 15) & (lateral.abs() < 1.35) & (height > -0.1)]
        vision = {"vehicle_voxels_in_corridor": len(central),
                  "nearest_vehicle_surface_forward_m": float(central.min()) if len(central) else None}
    trace = []
    stopped_ticks = longest_stop = 0
    for tick in range(65):
        state = env.state
        steer = route_steering(state["angle"])
        if driver is not None:
            wheel_angle = env.front_wheel_angle_deg() if driver.policy.steering_context else None
            controls = driver.control(geometry[0], semantic[0], state["speed"] / MAX_SPEED,
                                      steering_angle_deg=wheel_angle,
                                      regenerative_decel_mps2=env.regenerative_decel_mps2)
        elif name == "coast":
            controls = [steer, 0.0, 0.0]
        else:
            controls = [steer, 0.0, 1.0]
        _, _, done, truncated, result = env.step(controls)
        trace.append({"time_s": (tick + 1) * DT, "requested_action": list(map(float, controls)),
                      "gap_m": env.state["hazard_gap"], "speed_mps": result["speed_mps"], **result["actuation"]})
        if done or truncated:
            outcome = result["outcome"]
            break
        stopped_ticks = stopped_ticks + 1 if result["speed_mps"] < 0.25 else 0
        longest_stop = max(longest_stop, stopped_ticks)
        if stopped_ticks >= hold_ticks:
            outcome = "stopped"
            break
    else:
        outcome = "time_limit"
    return {
        "controller": name, "initial": start, "outcome": outcome, "final": trace[-1], "vision": vision,
        "longest_stop_s": longest_stop * DT,
        "simultaneous_requests": sum(row["requested_action"][1] > 0 and row["requested_action"][2] > 0 for row in trace),
        "blended_ticks": sum(row["friction_brake"] > 0 and row["regenerative_decel_mps2"] > 0 for row in trace),
        "trace": trace,
    }


def experiment(env, args):
    original = args.capture
    metadata = json.loads((original / "capture.json").read_text())
    if metadata["seed"] != args.seed:
        raise ValueError("Capture and replay seed must match.")
    rgb = np.load(original / "camera.npy", allow_pickle=False)
    controllers = [("coast", None), ("maximum_brake", None)]
    for name, checkpoint in (("baseline", args.baseline), ("candidate", args.candidate)):
        controllers.append((name, SemanticDriver(checkpoint, "cpu")))
    for name, checkpoint in args.compare or []:
        controllers.append((name, SemanticDriver(Path(checkpoint), "cpu")))
    results = []
    for repeat in range(1, args.repeats + 1):
        for name, driver in controllers:
            result = drive(env, args.seed, metadata.get("trigger_gap_m", 6.0), rgb, name, driver, hold_ticks=args.hold_ticks)
            initial = metadata["initial"]
            if any(abs(result["initial"][key] - initial[key]) > 0.25 for key in ("gap_m", "speed_mps", "progress_m")):
                raise RuntimeError(f"{name} initial state differs from capture: {result['initial']}, {initial}")
            result["repeat"] = repeat
            results.append(result)
            print({key: value for key, value in result.items() if key != "trace"}, flush=True)
    write_json(args.output, {
        "capture": metadata, "fixed_camera_observation": True, "required_stop_s": args.hold_ticks * DT, "results": results,
    })


def calibrate(env, args):
    rows = []
    for gap in args.scan_gaps:
        for name in ("coast", "maximum_brake"):
            result = drive(env, args.seed, gap, None, name, None)
            row = {"trigger_gap_m": gap, **{key: value for key, value in result.items() if key != "trace"}}
            rows.append(row)
            print(row, flush=True)
    write_json(args.output, {"seed": args.seed, "results": rows})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=2455)
    parser.add_argument("--seed", type=int, default=21510)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--trigger-gap", type=float, default=9.0)
    parser.add_argument("--scan-gaps", type=float, nargs="+")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--compare", action="append", nargs=2, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--hold-ticks", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.capture and not (args.baseline and args.candidate):
        parser.error("--capture requires both --baseline and --candidate.")
    if args.hold_ticks < 1 or args.repeats < 1:
        parser.error("Hold ticks and repeats must be positive.")
    if any(not np.isfinite(gap) or not 0 < gap < 20 for gap in [args.trigger_gap, *(args.scan_gaps or [])]):
        parser.error("Trigger gaps must be positive and below the initial lead distance of 20 m.")
    torch.set_num_threads(1)
    env = StationaryLead("Town04", "lead", port=args.port, horizon=400, longitudinal_control="pedals")
    try:
        if args.scan_gaps:
            calibrate(env, args)
        elif args.capture:
            experiment(env, args)
        else:
            capture(env, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
