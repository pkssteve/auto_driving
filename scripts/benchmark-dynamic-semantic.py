"""Compare camera policies while CARLA actors and the ego vehicle move."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw
import torch

from avlab.carla_env import DT
from avlab.carla_lab import camera_grid, save_video
from avlab.metrics import write_json
from avlab.dynamic_carla import MovingHazardEnv
from avlab.route_control import route_steering
from avlab.semantic_world import SemanticDriver
from avlab.voxel_lane import attenuate_lane_markings
from avlab.world_view import overhead_view, third_person_view


def montage(env, geometry, classes, label):
    panels = [camera_grid(env.camera_frames)]
    panels.extend(np.asarray(view(geometry.numpy(), classes.numpy())) for view in (overhead_view, third_person_view))
    image = Image.fromarray(np.concatenate(panels, axis=1))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, image.height - 16, panels[0].shape[1], image.height), fill=(12, 16, 22))
    draw.text((5, image.height - 14), label, fill="white")
    return np.asarray(image)


def pedestrian_clearance_metrics(initial, trace):
    """Measure clearance and requested controls while the pedestrian occupies the lane."""
    previous = [initial, *trace[:-1]] if trace else []
    indices = [index for index, state in enumerate(previous)
               if abs(state["actor_lateral_m"]) <= 1.5 and state["actor_route_gap_m"] > 0]
    entry = previous[indices[0]] if indices else None
    side = np.sign(initial["actor_lateral_m"])
    far_side = [-state["actor_lateral_m"] * side if side else abs(state["actor_lateral_m"]) for state in previous]
    crossing_exit = next((i for i in range(indices[0] + 1, len(previous)) if far_side[i] > 1.5), None) if indices else None
    resumed = (next((i for i in range(crossing_exit, len(trace)) if trace[i]["requested"][1] > .05), None)
               if crossing_exit is not None else None)
    return {
        "occupied_lane_ticks": len(indices),
        "occupied_lane_accelerator_ticks": sum(trace[index]["requested"][1] > .05 for index in indices),
        "occupied_lane_minimum_center_distance_m": min((previous[index]["center_distance_m"] for index in indices),
                                                       default=None),
        "occupied_lane_maximum_brake": max((trace[index]["requested"][2] for index in indices), default=None),
        "occupied_lane_mean_speed_mps": (sum(previous[index]["ego_speed_mps"] for index in indices) / len(indices)
                                         if indices else None),
        "pedestrian_entry_ego_speed_mps": entry["ego_speed_mps"] if entry is not None else None,
        "pedestrian_entry_route_gap_m": entry["actor_route_gap_m"] if entry is not None else None,
        "pre_occupancy_travel_m": entry["ego_progress_m"] - initial["ego_progress_m"] if entry is not None else None,
        "occupied_lane_travel_m": trace[indices[-1]]["ego_progress_m"] - entry["ego_progress_m"] if indices else None,
        "seconds_from_lane_exit_to_accelerator": (resumed - crossing_exit) * DT if resumed is not None else None,
    }


def lead_following_metrics(initial, trace):
    """Measure front-to-rear clearance, closing time, and response to a moving lead."""
    states = [initial, *trace]
    comparable = [abs(state["actor_lateral_m"] - state["ego_lateral_m"]) <= 1.5 for state in states]
    gaps = [state["bumper_gap_m"] for state, near in zip(states, comparable, strict=True) if near]
    clearances = [state["planar_box_clearance_lower_bound_m"] for state in states
                  if "planar_box_clearance_lower_bound_m" in state]
    time_to_contact = [max(0., state["bumper_gap_m"]) / (state["ego_speed_mps"] - state["actor_speed_mps"])
                       for state, near in zip(states, comparable, strict=True)
                       if near and state["ego_speed_mps"] - state["actor_speed_mps"] > .1]
    stopped = next((i for i, state in enumerate(states) if state["actor_speed_mps"] < .25), None)
    restarted = next((i for i, state in enumerate(states) if stopped is not None and i > stopped
                      and state["actor_speed_mps"] >= .5), None)
    response = (next((i for i in range(restarted, len(states)) if states[i]["ego_speed_mps"] >= .5), None)
                if restarted is not None else None)
    accelerator = sum(near and row["requested"][1] > .05 and state["ego_speed_mps"] > state["actor_speed_mps"] + .1
                      and state["bumper_gap_m"] < 5.
                      for state, row, near in zip(states[:-1], trace, comparable[:-1], strict=True))
    return {
        "minimum_bumper_gap_m": min(gaps, default=None),
        "minimum_planar_box_clearance_lower_bound_m": min(clearances, default=None),
        "minimum_time_to_contact_s": min(time_to_contact, default=None),
        "accelerator_while_closing_at_short_gap_ticks": accelerator,
        "lead_stopped_s": None if stopped is None else stopped * DT,
        "lead_restarted_s": None if restarted is None else restarted * DT,
        "ego_motion_after_lead_restart_s": None if response is None else (response - restarted) * DT,
    }


def lane_recovery_metrics(initial, trace, *, include_hold=False):
    """Measure the first and longest periods of moving within 0.30 m of lane center."""
    start = recovered = None
    longest = 0.0
    for state in [{**initial, "time_s": 0.0}, *trace]:
        if abs(state["ego_lateral_m"]) > 0.30 or state["ego_speed_mps"] < 1.0:
            start = None
            continue
        if start is None:
            start = state["time_s"]
        duration = state["time_s"] - start
        longest = max(longest, duration)
        if recovered is None and duration >= 0.50 - 1e-8:
            recovered = start
    metrics = {"lane_recovery_s": recovered,
               "maximum_lateral_error_m": max(abs(state["ego_lateral_m"]) for state in [initial, *trace])}
    if include_hold:
        metrics["longest_centered_moving_s"] = longest
        lateral_error = np.abs([state["ego_lateral_m"] for state in trace])
        metrics.update(
            distance_m=trace[-1]["ego_progress_m"] - initial["ego_progress_m"],
            lateral_error_p95_m=float(np.percentile(lateral_error, 95)),
            centered_fraction=float(np.mean(lateral_error <= 0.30)),
            moving_fraction=sum(state["ego_speed_mps"] >= 1.0 for state in trace) / len(trace),
        )
    return metrics


def describe_lane_route(route, initial, final):
    start = int(np.searchsorted(route.distances[1:], initial["ego_progress_m"]))
    end = int(np.searchsorted(route.distances[1:], max(initial["ego_progress_m"], final["ego_progress_m"])))
    directions = route.directions[start:end + 1]
    headings = np.degrees(np.unwrap(np.arctan2(directions[:, 1], directions[:, 0])))
    waypoint_distances = route.distances[start:end + 2]
    waypoint_heading = np.unwrap(np.deg2rad([point.transform.rotation.yaw
                                             for point in route.waypoints[start:end + 2]]))
    return {
        "start_road_id": route.waypoints[start].road_id,
        "start_lane_id": route.waypoints[start].lane_id,
        "road_ids": sorted({waypoint.road_id for waypoint in route.waypoints[start:end + 2]}),
        "heading_change_deg": float(headings[-1] - headings[0]),
        "total_heading_change_deg": float(np.abs(np.diff(headings)).sum()),
        "curvature_samples": {
            "progress_m": ((waypoint_distances[:-1] + waypoint_distances[1:]) * .5).tolist(),
            "curvature_inv_m": (np.diff(waypoint_heading) / np.diff(waypoint_distances)).tolist(),
        },
    }


def load_recorded_pedals(args):
    """Load a single complete lane reference for each requested seed."""
    report = json.loads(args.recorded_pedals.read_text())
    settings = {
        "town": args.town, "dt_s": DT, "camera_period_s": args.camera_every * DT, "event_ticks": args.event_ticks,
        "capture_only_rendering": args.capture_only_rendering, "steering": "policy",
        "lane_marking_strength": args.lane_marking_strength, "lane_road": args.lane_road,
        "lane_runway_m": args.lane_runway_m, "lane_start_offset_m": args.lane_start_offset,
        "lane_start_heading_deg": args.lane_start_heading, "sun_altitude_deg": args.sun_altitude,
        "approach_prepare_progress_m": args.approach_prepare_progress,
        "friction_force_gain_mps2": getattr(args, "friction_force_gain", None),
    }
    mismatches = [key for key, value in settings.items() if report.get(key) != value]
    if report.get("omitted_exposure_ticks", []) != args.omit_exposure:
        mismatches.append("omitted_exposure_ticks")
    if report.get("fixed_camera_exposure", False) != args.fixed_camera_exposure:
        mismatches.append("fixed_camera_exposure")
    if report.get("fixed_forward_gear", False) != args.fixed_forward_gear:
        mismatches.append("fixed_forward_gear")
    if mismatches or report.get("recorded_pedals"):
        raise ValueError(f"Recorded pedals require a policy-controlled reference with matching settings: {mismatches}")
    episodes = {}
    for seed in args.lane_seed or [37510]:
        matches = [row for row in report["results"] if row["seed"] == seed and row["scenario"] == "lane"]
        if len(matches) != 1:
            raise ValueError(f"Expected one lane reference for seed {seed}.")
        episode = matches[0]
        commands = np.asarray([tick["requested"] for tick in episode["trace"]], dtype=float)
        if (episode["outcome"] != "time_limit" or commands.shape != (args.event_ticks, 3)
                or not np.isfinite(commands).all() or (commands[:, 1:] < 0.).any() or (commands[:, 1:] > 1.).any()):
            raise ValueError(f"Incomplete or invalid recorded pedals for seed {seed}.")
        episodes[seed] = episode["initial"], commands[:, 1:]
    return episodes


def simulate(args, scenario, seed, name, driver, reference_start=None, recorded_pedals=None):
    env = MovingHazardEnv(args, scenario)
    frames, trace = [], []
    capture_ticks, capture_images, navigation, wheel_angles, regenerative_deceleration = [], [], [], [], []
    capture_transforms = []
    measured_speeds = []
    started = monotonic()
    try:
        env.prepare(seed)
        if args.sun_altitude is not None:
            weather = env.world.get_weather()
            weather.sun_altitude_angle = args.sun_altitude
            env.world.set_weather(weather)
        if driver is not None:
            driver.reset(previous_brake=1.0 if env.preparation_brake else 0.0)
        if driver is not None:
            observation = env.begin_live_images()
        elif reference_start is not None:
            target = reference_start["ego_progress_m"]
            for _ in range(60):
                if env.state["progress"] >= target - 0.12:
                    break
                env.advance_preparation()
            else:
                raise RuntimeError(f"Could not match the recorded approach for {scenario}.")
        else:
            for _ in range(args.camera_every + 4):
                env.advance_preparation()
        initial = env.hazard_measurements()
        initial["pre_event_steps"] = env.steps
        waypoint = env.route.waypoint(initial["ego_progress_m"])
        initial.update(road_id=waypoint.road_id, lane_id=waypoint.lane_id)
        if any(env.lane_start):
            initial.update(ego_heading_error_deg=env.staged_lane_heading, camera_alignment=env.first_camera_alignment)
        if reference_start is not None:
            margins = {"ego_progress_m": args.match_start_progress_tolerance, "ego_speed_mps": 0.30}
            if driver is not None:
                margins["ego_lateral_m"] = 0.10
                if any(env.lane_start):
                    margins["ego_heading_error_deg"] = 0.25
            if env.hazard is not None:
                margins.update(actor_route_gap_m=0.25, actor_lateral_m=0.10, actor_speed_mps=0.20)
            different_lane = any(key in reference_start and initial[key] != reference_start[key]
                                 for key in ("road_id", "lane_id"))
            if different_lane or any(abs(initial[key] - reference_start[key]) > margin for key, margin in margins.items()):
                raise RuntimeError(f"{scenario} simulated approach differs from the recorded start: {initial}.")
        env.event_active = True
        seen_frame = None
        outcome = "time_limit"
        stop_ticks = longest_stop = 0
        print(f"{scenario} {name} start {initial}", flush=True)
        for tick in range(args.event_ticks):
            camera_received = driver is not None and seen_frame != env.camera_frame_id
            if camera_received:
                assert seen_frame is None or env.camera_frame_id - seen_frame == args.camera_every
                seen_frame = env.camera_frame_id
            camera_update = camera_received and tick not in args.omit_exposure
            wheel_angle = (env.front_wheel_angle_deg()
                           if driver is not None and (args.save_cameras or driver.policy.steering_context) else None)
            regen = env.regenerative_decel_mps2
            if driver is not None:
                speed = driver.observed_speed(observation["nav"][0], env.state["speed"])
            if args.save_cameras and driver is not None:
                navigation.append(observation["nav"].copy())
                measured_speeds.append(env.state["speed"])
                wheel_angles.append(wheel_angle)
                regenerative_deceleration.append(regen)
                if camera_update:
                    capture_ticks.append(tick)
                    capture_images.append(observation["camera"].copy())
                    transform = env.ego.get_transform()
                    location, rotation = transform.location, transform.rotation
                    capture_transforms.append((location.x, location.y, location.z,
                                               rotation.pitch, rotation.yaw, rotation.roll))
            history_used = False
            if camera_update:
                geometry, semantic = driver.observe(observation["camera"], speed, time_s=tick * DT)
                semantic = attenuate_lane_markings(semantic, args.lane_marking_strength)
                action = driver.control(geometry, semantic, speed, steering_angle_deg=wheel_angle,
                                        regenerative_decel_mps2=regen)
                history_used = driver.motion_features is not None and bool(driver.motion_features[0, -1])
                lane_position = f", lateral {env.state['lateral']:+.3f} m" if scenario == "lane" else ""
                print(f"{scenario} {name} frame {seen_frame} at {tick * DT:.2f}s{lane_position}", flush=True)
            elif driver is not None:
                action = driver.control(geometry, semantic, speed, steering_angle_deg=wheel_angle,
                                        regenerative_decel_mps2=regen)
            elif name == "cruise":
                action = env.cruising()
            elif name == "yield_reference" and env.hazard_measurements()["actor_lateral_m"] < -1.50:
                action = env.cruising()
            else:
                action = [route_steering(env.state["angle"]), 0.0, 1.0]
            if args.video and camera_received:
                label = f"{name}  {tick * DT:.2f} s  ego {env.state['speed']:.1f} m/s"
                if not camera_update:
                    label += "  previous 3D scene"
                frames.append(montage(env, geometry, semantic, label))
            if driver is not None and args.steering == "route":
                action[0] = route_steering(env.state["angle"])
            applied = action if recorded_pedals is None else [action[0], *recorded_pedals[tick]]
            observation, _, terminated, truncated, info = env.step(applied)
            trace.append({"time_s": (tick + 1) * DT, "camera_frame": seen_frame, "camera_updated": camera_update,
                          "camera_received": camera_received,
                          "motion_history_updated": history_used,
                          "observed_front_wheel_angle_deg": wheel_angle,
                          "observed_regenerative_decel_mps2": regen,
                          "camera_lane_pose": driver.lane_geometry.pose if driver is not None and driver.lane_geometry is not None else None,
                          "heading_error_rad": env.state["heading_error_rad"],
                          "previous_brake": float(driver.brake_history[0, 0]) if driver is not None and driver.brake_history is not None else None,
                          "requested": list(map(float, action)), **env.hazard_measurements(), **info["actuation"]})
            if recorded_pedals is not None:
                trace[-1]["applied_request"] = list(map(float, applied))
            if truncated or (terminated and info["outcome"] != "safe_stop"):
                outcome = info["outcome"]
                break
            stop_ticks = stop_ticks + 1 if info["speed_mps"] < 0.25 else 0
            longest_stop = max(longest_stop, stop_ticks)
            if scenario == "lead" and args.lead_release_delay is None and stop_ticks >= 10 and tick >= args.camera_every * 2:
                outcome = "held_stop"
                break
            if scenario == "obstacle" and info["outcome"] == "safe_stop" and stop_ticks >= 10:
                outcome = "held_stop"
                break
        if args.video and frames:
            save_video(args.output / f"{scenario}-{name}-{seed}.mp4", frames, fps=1 / (DT * args.camera_every))
        if capture_images:
            nav = np.stack(navigation)
            np.savez_compressed(args.output / f"{scenario}-{name}-{seed}-cameras.npz",
                                rgb=np.stack(capture_images), ticks=np.asarray(capture_ticks),
                                ego_transform_xyz_pitch_yaw_roll=np.asarray(capture_transforms),
                                speed=nav[:, 0], measured_speed_mps=np.asarray(measured_speeds), nav=nav, dt_s=DT,
                                steering_angle_deg=np.asarray(wheel_angles),
                                regenerative_decel_mps2=np.asarray(regenerative_deceleration))
    finally:
        env.close()
    hazard = {}
    if scenario == "lane":
        hazard.update(lane_recovery_metrics(initial, trace, include_hold=True))
        hazard["lane_route"] = describe_lane_route(env.route, initial, trace[-1])
    if "actor_route_gap_m" in initial:
        initial_actor_position = initial["actor_route_gap_m"] + initial["ego_progress_m"]
        hazard = {
            "minimum_center_distance_m": min(row["center_distance_m"] for row in trace),
            "max_actor_longitudinal_displacement_m": max(abs(row["actor_route_gap_m"] + row["ego_progress_m"]
                                                              - initial_actor_position) for row in trace),
            "max_actor_lateral_displacement_m": max(abs(row["actor_lateral_m"] - initial["actor_lateral_m"]) for row in trace),
        }
        if scenario == "pedestrian":
            hazard.update(pedestrian_clearance_metrics(initial, trace))
        if scenario == "lead":
            hazard.update(lead_following_metrics(initial, trace))
    return {
        "controller": name, "scenario": scenario, "seed": seed, "initial": initial, "outcome": outcome,
        "event_steps": len(trace), "final": trace[-1], **hazard,
        "longest_stop_s": longest_stop * DT, "camera_frames": sum(row["camera_updated"] for row in trace),
        "motion_history_updates": sum(row["motion_history_updated"] for row in trace),
        "simultaneous_requests": sum(row["requested"][1] > 0 and row["requested"][2] > 0 for row in trace),
        "regeneration_ticks": sum(row["regenerative_decel_mps2"] > 0 for row in trace),
        "friction_brake_ticks": sum(row["friction_brake"] > 0 for row in trace),
        "wall_seconds": monotonic() - started, "render_setting_ticks": env.setting_ticks,
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=2465, type=int)
    parser.add_argument("--town", default="Town04", help="Short name of the installed CARLA map.")
    parser.add_argument("--lead-seed", default=37210, type=int)
    parser.add_argument("--lead-cruise-speed", type=float, default=4.0,
                        help="Target speed in m/s for the simulated lead actor before braking and after release.")
    parser.add_argument("--lead-event-brake", type=float, default=1.0,
                        help="Friction brake request applied to the lead actor during the event.")
    parser.add_argument("--lead-release-delay", type=float,
                        help="Resume driving this many simulated seconds after the lead vehicle stops.")
    parser.add_argument("--obstacle-seed", default=4400, type=int)
    parser.add_argument("--lane-seed", type=int, action="append")
    parser.add_argument("--lane-road", type=int, nargs=2, metavar=("ROAD", "LANE"),
                        help="Stage the trial on a specific continuous lane.")
    parser.add_argument("--lane-runway-m", type=float,
                        help="Minimum lane length after preparation for a trial on a short road.")
    parser.add_argument("--lane-start-offset", type=float, default=0.0,
                        help="Stage a signed lateral offset in meters, positive to the right.")
    parser.add_argument("--lane-start-heading", type=float, default=0.0,
                        help="Stage a signed heading error in degrees relative to the lane tangent.")
    parser.add_argument("--pedestrian-seed", action="append", type=int)
    parser.add_argument("--pedestrian-conflict", action="store_true",
                        help="Start the walker near the lane and pause in the lane during the event.")
    parser.add_argument("--pedestrian-release-delay", type=float,
                        help="Resume walking after this many simulated seconds in the lane.")
    parser.add_argument("--start-stopped", action="store_true",
                        help="Prepare a stopped vehicle behind a pedestrian who is already in the lane.")
    parser.add_argument("--approach-prepare-progress", type=float, default=33.5,
                        help="Route progress in meters at which camera warm-up starts on a moving pedestrian run.")
    parser.add_argument("--scenario", action="append", choices=("lane", "lead", "pedestrian", "obstacle"))
    parser.add_argument("--camera-every", default=14, type=int)
    parser.add_argument("--omit-exposure", action="append", default=[], type=int, metavar="TICK",
                        help="Feed the last reconstructed scene to the policy at this scheduled exposure tick.")
    parser.add_argument("--sun-altitude", type=float,
                        help="Override the CARLA sun altitude in degrees for a lighting trial.")
    parser.add_argument("--steering", choices=("policy", "route"), default="policy",
                        help="Use map-based steering only as a simulator reference.")
    parser.add_argument("--event-ticks", default=68, type=int)
    parser.add_argument("--lane-marking-strength", default=1., type=float,
                        help="Scale lane-paint evidence after reconstruction in a lane-only test.")
    parser.add_argument("--model", nargs=2, action="append", metavar=("LABEL", "PATH"))
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--match-start-report", type=Path)
    parser.add_argument("--match-start-progress-tolerance", type=float, default=.25,
                        help="Maximum longitudinal start difference in meters for a paired drive.")
    parser.add_argument("--recorded-pedals", type=Path,
                        help="Replay a prior lane trial's pedals while using the model's steering.")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--save-cameras", action="store_true", help="Save new RGB frames and the per-tick model speed.")
    parser.add_argument("--capture-only-rendering", action="store_true",
                        help="Render the exposure tick and two preceding physics ticks.")
    parser.add_argument("--fixed-camera-exposure", action="store_true",
                        help="Use fixed daylight exposure when testing camera repeatability.")
    parser.add_argument("--fixed-forward-gear", action="store_true",
                        help="Hold the simulated ego vehicle in its forward gear for drivetrain experiments.")
    parser.add_argument("--friction-force-gain", type=float,
                        help="Use an experimental continuous friction force in m/s² at full brake input.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.camera_every, args.event_ticks) < 1 or not (args.model or args.references):
        parser.error("Specify model(s) or --references and positive tick settings.")
    if args.friction_force_gain is not None and (not np.isfinite(args.friction_force_gain) or args.friction_force_gain <= 0.):
        parser.error("--friction-force-gain must be finite and positive.")
    if (args.omit_exposure and not args.model) or any(
            tick <= 0 or tick >= args.event_ticks or tick % args.camera_every for tick in args.omit_exposure):
        parser.error("Omit exposures only on scheduled ticks after the first observation in a model trial.")
    args.omit_exposure = sorted(set(args.omit_exposure))
    if not 0 <= args.lane_marking_strength <= 1:
        parser.error("Lane-marking strength must be between 0 and 1.")
    if args.lane_marking_strength != 1. and (args.scenario != ["lane"] or args.references or args.steering != "policy"):
        parser.error("Reduced lane paint requires a policy-controlled lane-only trial.")
    if args.lane_road and args.scenario not in (["lane"], ["lead"], ["obstacle"]):
        parser.error("A specified lane requires a single lane, lead, or obstacle scenario.")
    if not 0. < args.lead_cruise_speed <= 6. or not 0. < args.lead_event_brake <= 1.:
        parser.error("Lead speed must be between 0 and 6 m/s and braking must be above 0 and at most 1.")
    if (args.lead_cruise_speed, args.lead_event_brake) != (4., 1.) and args.scenario is not None and "lead" not in args.scenario:
        parser.error("Lead motion settings require a lead trial.")
    if args.lead_release_delay is not None and ((args.scenario is not None and "lead" not in args.scenario)
            or not np.isfinite(args.lead_release_delay) or args.lead_release_delay < DT):
        parser.error("--lead-release-delay requires a lead trial and a positive duration.")
    if args.lane_runway_m is not None and (not args.lane_road or not np.isfinite(args.lane_runway_m)
                                          or args.lane_runway_m <= 0):
        parser.error("--lane-runway-m requires a specified lane and a positive distance.")
    if args.match_start_report and args.references and args.model:
        parser.error("--match-start-report requires either learned models or reference controllers.")
    if args.match_start_report and args.recorded_pedals:
        parser.error("--recorded-pedals already supplies the matched start.")
    if not np.isfinite(args.match_start_progress_tolerance) or args.match_start_progress_tolerance <= 0:
        parser.error("The start progress tolerance must be finite and positive.")
    if args.match_start_progress_tolerance != .25 and not args.match_start_report:
        parser.error("A custom start progress tolerance needs --match-start-report.")
    if args.recorded_pedals and (args.scenario != ["lane"] or args.references or args.steering != "policy"):
        parser.error("--recorded-pedals requires a learned steering policy in a lane-only trial.")
    if args.pedestrian_release_delay is not None and (not args.pedestrian_conflict
            or not np.isfinite(args.pedestrian_release_delay) or args.pedestrian_release_delay < DT):
        parser.error("--pedestrian-release-delay requires --pedestrian-conflict and a positive duration.")
    if args.start_stopped and (args.scenario != ["pedestrian"] or args.pedestrian_release_delay is None):
        parser.error("--start-stopped requires a pedestrian-only test with a release delay.")
    if not 0 <= args.approach_prepare_progress <= 40:
        parser.error("--approach-prepare-progress must be between 0 and 40 meters.")
    if args.sun_altitude is not None and not -90 <= args.sun_altitude <= 90:
        parser.error("--sun-altitude must be between -90 and 90 degrees.")
    if not (-1.25 <= args.lane_start_offset <= 1.25 and -10 <= args.lane_start_heading <= 10):
        parser.error("Lane start pose must be within 1.25 meters and 10 degrees of the lane center and heading.")
    if (args.lane_start_offset or args.lane_start_heading) and (args.scenario != ["lane"] or args.references):
        parser.error("A staged lane pose requires a camera model in a lane-only trial.")
    torch.set_num_threads(1)
    controllers = {"cruise": None, "maximum_brake": None} if args.references else {}
    if args.references and args.pedestrian_release_delay is not None:
        controllers["yield_reference"] = None
    for name, path in args.model or []:
        if name in controllers or not name.replace("-", "").isalnum():
            parser.error(f"Invalid or duplicate controller label: {name}")
        controllers[name] = SemanticDriver(Path(path), "cpu")
        if args.lane_marking_strength != 1. and controllers[name].policy.voxel_lane is None:
            parser.error("Reduced lane paint requires a policy that reads voxel lane evidence.")
    pedal_references = load_recorded_pedals(args) if args.recorded_pedals else {}
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    scenarios = args.scenario or ("lead", "pedestrian")
    starts = {}
    if args.match_start_report:
        previous = json.loads(args.match_start_report.read_text())
        if previous.get("town", "Town04") != args.town:
            parser.error("Reference map must match the live report.")
        if previous["event_ticks"] != args.event_ticks or previous["camera_period_s"] != args.camera_every * DT:
            parser.error("Reference tick settings must match the live report.")
        if previous.get("omitted_exposure_ticks", []) != args.omit_exposure:
            parser.error("Reference missing exposure ticks must match the live report.")
        if previous.get("lead_release_delay_s") != args.lead_release_delay:
            parser.error("Reference lead release timing must match the live report.")
        if (previous.get("lead_cruise_speed_mps", 4.), previous.get("lead_event_brake", 1.)) != (
                args.lead_cruise_speed, args.lead_event_brake):
            parser.error("Reference lead speed and braking must match the live report.")
        if previous.get("pedestrian_conflict", False) != args.pedestrian_conflict:
            parser.error("Reference pedestrian staging must match the live report.")
        if previous.get("pedestrian_release_delay_s") != args.pedestrian_release_delay:
            parser.error("Reference pedestrian release timing must match the live report.")
        if previous.get("start_stopped", False) != args.start_stopped:
            parser.error("Reference stopped-start configuration must match the live report.")
        if previous.get("approach_prepare_progress_m", 33.5) != args.approach_prepare_progress:
            parser.error("Reference approach preparation must match the live report.")
        if previous.get("lane_road") != args.lane_road or previous.get("lane_runway_m") != args.lane_runway_m:
            parser.error("Reference road, lane, and runway must match the live report.")
        if previous.get("sun_altitude_deg") != args.sun_altitude:
            parser.error("Reference sun altitude must match the live report.")
        past_pose = previous.get("lane_start_offset_m", 0), previous.get("lane_start_heading_deg", 0)
        if args.references and any(past_pose):
            parser.error("Use learned models and the same pose flags to compare staged lane starts.")
        if past_pose != (args.lane_start_offset, args.lane_start_heading):
            parser.error("Reference lateral offset and heading must match the live report.")
        for episode in previous["results"]:
            if episode["camera_frames"]:
                starts.setdefault((episode["scenario"], episode["seed"]), episode)
        if any(not any(kind == scenario for kind, _ in starts) for scenario in scenarios):
            parser.error("The live report must contain camera trials for every requested reference scenario.")
    for scenario in scenarios:
        preferred_seeds = {"lane": args.lane_seed or [37510], "lead": [args.lead_seed], "obstacle": [args.obstacle_seed],
                           "pedestrian": args.pedestrian_seed or [37310]}
        seeds = [seed for kind, seed in starts if kind == scenario] if starts else preferred_seeds[scenario]
        for seed in seeds:
            matched = starts.get((scenario, seed))
            for name, driver in controllers.items():
                if name == "yield_reference" and scenario != "pedestrian":
                    continue
                reference = matched["initial"] if matched else None
                reference, pedals = pedal_references.get(seed, (reference, None))
                result = simulate(args, scenario, seed, name, driver, reference, pedals)
                results.append(result)
                print({key: value for key, value in result.items() if key != "trace"}, flush=True)
                write_json(args.output / "report.json", {
                    "town": args.town, "camera_period_s": args.camera_every * DT, "dt_s": DT,
                    "omitted_exposure_ticks": args.omit_exposure,
                    "sun_altitude_deg": args.sun_altitude,
                    "lane_start_offset_m": args.lane_start_offset,
                    "lane_start_heading_deg": args.lane_start_heading,
                    "lane_road": args.lane_road,
                    "lane_runway_m": args.lane_runway_m,
                    "steering": args.steering,
                    "lead_release_delay_s": args.lead_release_delay,
                    "lead_cruise_speed_mps": args.lead_cruise_speed, "lead_event_brake": args.lead_event_brake,
                    "lane_marking_strength": args.lane_marking_strength,
                    "event_ticks": args.event_ticks, "models": dict(args.model or []), "results": results,
                    "pedestrian_conflict": args.pedestrian_conflict,
                    "pedestrian_release_delay_s": args.pedestrian_release_delay,
                    "start_stopped": args.start_stopped,
                    "approach_prepare_progress_m": args.approach_prepare_progress,
                    "capture_only_rendering": args.capture_only_rendering,
                    "fixed_camera_exposure": args.fixed_camera_exposure,
                    "fixed_forward_gear": args.fixed_forward_gear,
                    "friction_force_gain_mps2": args.friction_force_gain,
                    "matched_live_start": str(args.match_start_report) if args.match_start_report else None,
                    "matched_start_progress_tolerance_m": (args.match_start_progress_tolerance
                                                          if args.match_start_report or args.recorded_pedals else None),
                    "recorded_pedals": str(args.recorded_pedals) if args.recorded_pedals else None,
                })


if __name__ == "__main__":
    main()
