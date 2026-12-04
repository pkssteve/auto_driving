"""Compare 3D update cadence with paired live CARLA lane rollouts."""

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


def run_attempt(args, checkpoint, condition, reconstruction_every, trace_path):
    road, lateral, paint, exposure = condition
    env = TRAIN["LaneRecovery"](args.port, args.base_checkpoint, continuous_rendering=True,
                                camera_every=args.camera_every, reconstruction_every=reconstruction_every)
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
    reference_every = TRAIN["CAMERA_EVERY"]
    if not 0 < args.camera_every < reference_every or reference_every % args.camera_every:
        parser.error("--camera-every must divide the slower reconstruction interval.")
    original = json.loads(args.reference_scores.read_text())
    original_model = original["models"]["trained"]
    if sha256(args.checkpoint.read_bytes()).hexdigest() != original_model["sha256"]:
        parser.error("The PPO checkpoint must match the previously evaluated candidate.")
    torch.set_num_threads(1)
    checkpoint = PPO.load(args.checkpoint, device="cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"reference_scores": str(args.reference_scores), "model_ticks": checkpoint.num_timesteps,
              "model_sha256": original_model["sha256"], "camera_sensor_every": args.camera_every,
              "reference_reconstruction_every": reference_every, "new_reconstruction_every": args.camera_every,
              "start_limits": START_LIMITS, "comparisons": {}}
    cadence = {"reference": reference_every, "faster_reconstruction": args.camera_every}
    TRAIN["write"](args.output, report)
    for index, condition in enumerate(original["conditions"]):
        if time() + 240 > args.end_epoch:
            break
        road, lateral, paint, exposure = condition
        label = f"{road}-{lateral:+.2f}-{paint:g}-{exposure}"
        existing = original["evaluation"].get(label)
        if not existing or not existing["paired_start_valid"]:
            continue
        row = {"attempts": []}
        report["comparisons"][label] = row
        for attempt in (1, 2):
            if time() + 240 > args.end_epoch:
                break
            runs = {}
            roles = tuple(cadence) if (index + attempt) % 2 else tuple(reversed(cadence))
            try:
                for role in roles:
                    row["in_progress"] = {"attempt": attempt, "role": role, "completed": runs}
                    TRAIN["write"](args.output, report)
                    measured = run_attempt(args, checkpoint, condition, cadence[role],
                                           args.output / f"{label}-{attempt}-{role}.json")
                    if measured is None:
                        return
                    runs[role] = measured
            except RuntimeError as error:
                if not any(text in str(error) for text in ("image for CARLA frame", "camera advanced to frame")):
                    raise
                row.pop("in_progress", None)
                row["attempts"].append({"attempt": attempt, "error": str(error), "valid_start": False})
                TRAIN["write"](args.output, report)
                continue
            row.pop("in_progress", None)
            before, after = runs["reference"], runs["faster_reconstruction"]
            differences = {name: abs(before[name] - after[name]) for name in START_LIMITS}
            valid = all(difference <= START_LIMITS[name] for name, difference in differences.items())
            row["attempts"].append({"attempt": attempt, "valid_start": valid,
                                    "order": roles, "start_differences": differences, **runs})
            row["verdict"] = judge(before, after) if valid else "검증 보류"
            TRAIN["write"](args.output, report)
            print(label, row["verdict"], flush=True)
            if valid:
                break


if __name__ == "__main__":
    main()
