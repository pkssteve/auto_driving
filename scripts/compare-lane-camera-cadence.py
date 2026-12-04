"""Compare faster 3D updates with previously scored live CARLA lane rollouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import time

import numpy as np
from stable_baselines3 import PPO
import torch


TRAIN = runpy.run_path(str(Path(__file__).with_name("train-semantic-lane-recovery.py")))
START_LIMITS = {"initial_lateral_m": .035, "initial_progress_m": .10,
                "initial_heading_deg": .12, "initial_speed_mps": .12}


def moving_metrics(trace):
    centered = longest = streak = stopped = 0
    for step in trace:
        is_moving = step["speed_mps"] >= 1.0
        stopped += step["speed_mps"] < .2
        if is_moving and step["lateral_error_m"] <= .30:
            centered += 1
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    return {"centered_while_moving_ticks": centered,
            "longest_moving_centered_s": longest * TRAIN["DT"], "stopped_ticks": stopped}


def run_attempt(args, checkpoint, road, lateral, paint, exposure, trace_path):
    env = TRAIN["LaneRecovery"](args.port, args.base_checkpoint, continuous_rendering=True,
                                camera_every=args.camera_every)
    try:
        env.evaluation = (road, lateral, float(np.sign(lateral)) * 3.)
        env.evaluation_marking_strength = paint
        env.evaluation_fixed_exposure = exposure == "fixed"
        obs, _ = env.reset(seed=30177)
        while time() < args.end_epoch:
            action = checkpoint.predict(obs, deterministic=True)[0]
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                trace_path.write_text(json.dumps(env.trace, indent=2) + "\n")
                return dict(info["lane_result"], movement=moving_metrics(env.trace))
        return None
    finally:
        env.close()


def judge(before, after):
    baseline, candidate = before["movement"], after["movement"]
    center_delta = candidate["centered_while_moving_ticks"] - baseline["centered_while_moving_ticks"]
    duration_delta = candidate["longest_moving_centered_s"] - baseline["longest_moving_centered_s"]
    failures = {"out_of_lane", "collision", "crash_human"}
    if after["outcome"] in failures and (before["outcome"] not in failures or after["ticks"] < before["ticks"] - 1):
        return "악화됨"
    progressed = after["distance_m"] >= .9 * before["distance_m"]
    if center_delta <= -6 or (not progressed and center_delta <= 0):
        return "악화됨"
    if after["outcome"] not in failures and progressed and center_delta >= 6 and duration_delta >= .15 - 1e-9:
        return "개선됨"
    return "효과 없음"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end-epoch", type=int, required=True)
    parser.add_argument("--camera-every", type=int, default=7)
    args = parser.parse_args()
    if not 0 < args.camera_every < TRAIN["CAMERA_EVERY"]:
        parser.error("--camera-every must be positive and shorter than the reference camera cadence.")
    original = json.loads(args.reference_scores.read_text())
    original_model = original["models"]["trained"]
    if sha256(args.checkpoint.read_bytes()).hexdigest() != original_model["sha256"]:
        parser.error("The PPO checkpoint must match the previously evaluated candidate.")
    torch.set_num_threads(1)
    checkpoint = PPO.load(args.checkpoint, device="cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"reference_scores": str(args.reference_scores), "model_ticks": checkpoint.num_timesteps,
              "model_sha256": original_model["sha256"], "reference_camera_every": TRAIN["CAMERA_EVERY"],
              "new_camera_every": args.camera_every, "start_limits": START_LIMITS, "comparisons": {}}
    TRAIN["write"](args.output, report)
    for road, lateral, paint, exposure in original["conditions"]:
        if time() + 240 > args.end_epoch:
            break
        label = f"{road}-{lateral:+.2f}-{paint:g}-{exposure}"
        existing = original["evaluation"].get(label)
        if not existing or not existing["paired_start_valid"]:
            continue
        before = existing["trained"]
        row = {"reference": before, "attempts": []}
        report["comparisons"][label] = row
        for attempt in (1, 2):
            if time() + 240 > args.end_epoch:
                break
            try:
                after = run_attempt(args, checkpoint, road, lateral, paint, exposure,
                                    args.output / f"{label}-{attempt}.json")
            except RuntimeError as error:
                if not any(text in str(error) for text in ("image for CARLA frame", "camera advanced to frame")):
                    raise
                row["attempts"].append({"attempt": attempt, "error": str(error), "valid_start": False})
                TRAIN["write"](args.output, report)
                continue
            if after is None:
                return
            differences = {name: abs(before[name] - after[name]) for name in START_LIMITS}
            valid = all(difference <= START_LIMITS[name] for name, difference in differences.items())
            row["attempts"].append({"attempt": attempt, "valid_start": valid,
                                    "start_differences": differences, "faster_camera": after})
            row["verdict"] = judge(before, after) if valid else "검증 보류"
            TRAIN["write"](args.output, report)
            print(label, row["verdict"], flush=True)
            if valid:
                break


if __name__ == "__main__":
    main()
