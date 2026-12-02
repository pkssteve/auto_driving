"""Compare pedal commands on the same RGB frames and speed trace."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from avlab.metrics import write_json
from avlab.photometric import adjust_rgb
from avlab.semantic_world import SemanticDriver
from avlab.voxel_lane import attenuate_lane_markings


def replay(driver, frames, exposure_ticks, speeds, dt, *, steering_angles=None, regeneration=None,
           measured_speeds=None, marking_strength=1.0):
    if steering_angles is None and driver.policy.steering_context:
        raise ValueError("This model requires saved front wheel angle telemetry for every control tick.")
    if steering_angles is not None and (steering_angles.shape != speeds.shape or not np.isfinite(steering_angles).all()):
        raise ValueError("Front wheel angle telemetry must be finite and aligned with the speed samples.")
    if regeneration is None and driver.policy.regen_context:
        raise ValueError("This model requires saved applied regenerative deceleration for every control tick.")
    if regeneration is not None and (regeneration.shape != speeds.shape or not np.isfinite(regeneration).all()):
        raise ValueError("Regeneration telemetry must be finite and aligned with the speed samples.")
    if measured_speeds is None:
        measured_speeds = [None] * len(speeds)
    elif (measured_speeds.shape != speeds.shape or not np.isfinite(measured_speeds).all()
          or (measured_speeds < 0).any()):
        raise ValueError("Measured speed must be finite, nonnegative, and aligned with the navigation samples.")
    driver.reset()
    captures = dict(zip(exposure_ticks, frames, strict=True))
    commands = []
    for tick, (navigation_speed, measured_speed) in enumerate(zip(speeds, measured_speeds, strict=True)):
        speed = driver.observed_speed(navigation_speed, measured_speed)
        angle = None if steering_angles is None else float(steering_angles[tick])
        regen = None if regeneration is None else float(regeneration[tick])
        if tick in captures:
            geometry, semantic = driver.observe(captures[tick], speed, time_s=tick * dt)
            semantic = attenuate_lane_markings(semantic, marking_strength)
        action = driver.control(geometry, semantic, speed, steering_angle_deg=angle,
                                regenerative_decel_mps2=regen)
        commands.append(action)
    return np.asarray(commands)


def summarize(actions, exposure_ticks, dt):
    brake = actions[:, 2]
    accelerator = actions[:, 1]
    active = brake > 0.1
    return {
        "braking_ticks": int(active.sum()), "braking_observations": int(active[exposure_ticks].sum()),
        "first_brake_s": float(np.flatnonzero(active)[0] * dt) if active.any() else None,
        "maximum_brake": float(brake.max()),
        "brake_integral_s": float(brake.sum() * dt),
        "simultaneous_pedal_ticks": int(((brake > 0) & (accelerator > 0)).sum()),
        "requested": actions.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", nargs=2, action="append", metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--camera-stride", type=int, default=1, help="Keep every Nth exposure from the same recording.")
    parser.add_argument("--brightness", type=float, default=0.0, help="Add this offset to 8-bit RGB values.")
    parser.add_argument("--contrast", type=float, default=1.0, help="Scale RGB contrast around 128.")
    parser.add_argument("--verify-report", type=Path, help="Check the original live controller actions.")
    args = parser.parse_args()
    if args.camera_stride < 1:
        parser.error("--camera-stride must be positive.")
    if not isfinite(args.brightness) or not isfinite(args.contrast) or args.contrast <= 0:
        parser.error("Brightness and contrast must be finite, with contrast greater than zero.")
    if args.verify_report and (args.camera_stride, args.brightness, args.contrast) != (1, 0, 1):
        parser.error("Verification requires the original camera exposures and RGB values.")
    torch.set_num_threads(1)
    with np.load(args.capture, allow_pickle=False) as data:
        frames, exposure_ticks, speeds, dt = (data[name] for name in ("rgb", "ticks", "speed", "dt_s"))
        steering_angles = data.get("steering_angle_deg")
        regeneration = data.get("regenerative_decel_mps2")
        measured_speeds = data.get("measured_speed_mps")
    if (exposure_ticks.ndim != 1 or len(exposure_ticks) != len(frames) or not len(exposure_ticks)
            or exposure_ticks[0] != 0 or (np.diff(exposure_ticks) <= 0).any()
            or speeds.ndim != 1 or exposure_ticks[-1] >= len(speeds)
            or not np.isfinite(speeds).all() or not np.isfinite(dt) or dt <= 0):
        raise ValueError("Capture has invalid camera timestamps or speed inputs.")
    frames = adjust_rgb(frames[::args.camera_stride], brightness=args.brightness, contrast=args.contrast)
    exposure_ticks = exposure_ticks[::args.camera_stride]
    results = {}
    original = None
    marking_strength = 1.
    if args.verify_report:
        report = json.loads(args.verify_report.read_text())
        marking_strength = report.get("lane_marking_strength", 1.)
        if report.get("steering") == "route":
            parser.error("Route reference steering comes from CARLA. Omit --verify-report to replay only the checkpoint.")
        rows = report["results"]
        original, = (row for row in rows if args.capture.name == (
            f"{row['scenario']}-{row['controller']}-{row['seed']}-cameras.npz"))
    for label, path in args.model:
        if label in results:
            parser.error(f"Duplicate model label: {label}")
        driver = SemanticDriver(Path(path), "cpu")
        commands = replay(driver, frames, exposure_ticks, speeds, float(dt), steering_angles=steering_angles,
                          regeneration=regeneration, measured_speeds=measured_speeds, marking_strength=marking_strength)
        if original is not None and label == original["controller"]:
            recorded = np.array([row["requested"] for row in original["trace"]])
            np.testing.assert_allclose(commands, recorded, atol=2e-6, rtol=0)
        results[label] = summarize(commands, exposure_ticks, float(dt))
        print(label, {key: value for key, value in results[label].items() if key != "requested"}, flush=True)
    if original is not None and original["controller"] not in results:
        parser.error(f"Include the original live controller as {original['controller']!r} to verify actions.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.output, {"capture": str(args.capture), "dt_s": float(dt), "camera_ticks": exposure_ticks.tolist(),
                             "camera_stride": args.camera_stride, "brightness": args.brightness,
                             "contrast": args.contrast,
                             "tick_count": len(speeds), "original_actions_verified": original is not None,
                             "steering_angle_telemetry": steering_angles is not None,
                             "regeneration_telemetry": regeneration is not None,
                             "measured_speed_telemetry": measured_speeds is not None,
                             "results": results})


if __name__ == "__main__":
    main()
