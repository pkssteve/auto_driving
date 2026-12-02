"""Optimize a learned pedal correction on camera-derived 3D driving replays."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER, PEDESTRIAN, VEHICLE
from avlab.semantic_world import PEDAL_RECOVERY_CONTEXT, ReconstructedScene, SemanticDriver, SemanticPedalPolicy, decode_pedals
from avlab.surround import GRID_ORIGIN, GRID_SHAPE, VOXEL_EDGE
from avlab.voxel_lane import attenuate_lane_markings


def read_recording(folder, controller, seed=None):
    report = json.loads((folder / "report.json").read_text())
    matches = [row for row in report["results"] if row["controller"] == controller
               and (seed is None or row["seed"] == seed)]
    if len(matches) != 1:
        raise ValueError(f"Choose one controller and seed in {folder}; found {len(matches)} matches.")
    episode, = matches
    with np.load(folder / f"{episode['scenario']}-{controller}-{episode['seed']}-cameras.npz", allow_pickle=False) as raw:
        frames = raw["rgb"]
        capture = {name: raw[name] for name in raw.files if name != "rgb"}
    trace = [episode["initial"], *episode["trace"][:-1]]
    capture.setdefault("measured_speed_mps", np.asarray([row["ego_speed_mps"] for row in trace]))
    capture.setdefault("steering_angle_deg", np.zeros(len(trace)))
    capture.setdefault("regenerative_decel_mps2", np.zeros(len(trace)))
    capture["lateral"] = np.asarray([row.get("actor_lateral_m", np.inf) for row in trace])
    capture["gap"] = np.asarray([row.get("actor_route_gap_m", np.inf) for row in trace])
    capture["actor_speed"] = np.asarray([row.get("actor_speed_mps", 0.) for row in trace])
    capture["previous_brake"] = float(report.get("start_stopped", False))
    return frames, capture, report.get("lane_marking_strength", 1.)


@torch.inference_mode()
def read_archive(folder, kind, driver):
    def read(name):
        return np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    camera, nav = read("camera"), read("nav")
    size = len(camera)
    speed = np.array(nav[:, 0])
    gap, lateral = np.full(size, np.inf), np.full(size, np.inf)
    if kind != "lane":
        category = {"pedestrian": PEDESTRIAN, "obstacle": OBSTACLE, "lead": VEHICLE}[kind]
        x, y, z = (origin + (np.arange(n) + .5) * stride for origin, n, stride in zip(
            GRID_ORIGIN, (GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0]), VOXEL_EDGE, strict=True))
        region = np.ix_((z >= -.5) & (z < 2.25), (x > 1.5) & (x < 26.), np.abs(y) < 5.25)
        xs, ys = x[region[1].ravel()], y[region[2].ravel()]
        for i, (depth, tag) in enumerate(zip(read("depth_cm"), read("semantic"), strict=True)):
            labels = torch.tensor(tag[None], dtype=torch.long)
            labels = torch.where(labels < len(CLASSES), labels, OTHER)
            volume = driver.scene.project(torch.tensor(depth[None], dtype=torch.float32) / 100., labels)
            _, along, across = np.where(volume[0, category].numpy()[region])
            if len(along):
                front = along == along.min()
                gap[i], lateral[i] = xs[along.min()], np.median(ys[across[front]])
    capture = dict(ticks=np.arange(size), speed=speed, dt_s=np.array(.25), measured_speed_mps=speed * MAX_SPEED,
                   steering_angle_deg=np.zeros(size), regenerative_decel_mps2=np.zeros(size),
                   gap=gap, lateral=lateral, actor_speed=np.zeros(size), previous_brake=0.)
    return camera, capture, 1.


@torch.inference_mode()
def prepare(case, driver):
    folder = Path(case["folder"])
    if case.get("archive"):
        rgb, capture, paint = read_archive(folder, case["kind"], driver)
    else:
        rgb, capture, paint = read_recording(folder, case.get("controller", "candidate"), case.get("seed"))
    frames = {}
    driver.reset(previous_brake=capture["previous_brake"])
    for tick, image in zip(capture["ticks"], rgb, strict=True):
        speed = driver.observed_speed(capture["speed"][tick], capture["measured_speed_mps"][tick])
        geometry, semantic = driver.observe(np.array(image), speed, time_s=int(tick) * float(capture["dt_s"]))
        semantic = attenuate_lane_markings(semantic, paint)
        frames[int(tick)] = driver.reconstructed_scene(geometry, semantic)
    return case["kind"], capture, frames


@torch.inference_mode()
def replay(driver, sample, *, exclude=None):
    _, capture, exposures = sample
    driver.reset(previous_brake=capture["previous_brake"])
    inputs, logits, actions = [], [], []
    for tick, (nav, measured, angle, regen) in enumerate(zip(capture["speed"], capture["measured_speed_mps"],
                                                           capture["steering_angle_deg"],
                                                           capture["regenerative_decel_mps2"], strict=True)):
        speed = driver.observed_speed(nav, measured)
        if tick in exposures:
            scene = exposures[tick]
            if exclude is not None:
                semantics = scene.semantics.clone()
                semantics[exclude].zero_()
                support = torch.zeros_like(scene.pedestrian_support) if exclude == PEDESTRIAN else scene.pedestrian_support
                scene = ReconstructedScene(scene.geometry, semantics, support, scene.lane_pose)
            geometry, semantics = driver.observe_reconstructed(scene, speed, time_s=tick * float(capture["dt_s"]))
        features = driver.policy_features(geometry, semantics, speed, steering_angle_deg=float(angle),
                                          regenerative_decel_mps2=float(regen))
        speed_tensor = features.new_tensor([speed])
        raw = driver.policy.speed_adjusted_logits(features, speed_tensor)
        inputs.append(driver.policy.recovery_features(features, speed_tensor, raw[:, 1:])[0])
        logits.append(raw[0, 1:])
        action = decode_pedals(driver.policy.actions(features, speed_tensor), signed=driver.signed_pedals)[0]
        actions.append(action.numpy())
        driver.remember_action(action)
    return torch.stack(inputs).numpy(), torch.stack(logits).numpy(), np.stack(actions)


def labels(kind, data, actions):
    """Construct training-only intervals from the simulator's actor positions."""
    speed, gap, lateral = (data[name] for name in ("measured_speed_mps", "gap", "lateral"))
    risk = (gap > 0) & (np.abs(lateral) <= 1.5)
    throttle, brake = actions[:, 1], actions[:, 2]
    original = throttle - brake
    target = original.copy()
    weight = np.ones(len(speed), dtype=np.float32)
    hold = np.zeros(len(speed), dtype=bool)
    if kind == "lane":
        # Keep propulsion and normal speed regulation in previously clear recordings.
        target = np.where((speed <= 6.08) & (brake > 0), .03, target)
        target = np.where(speed > 6.08, np.minimum(target, -.13 * (speed - 6.08)), target)
        weight += 2. * ((brake > .08) & (speed <= 6.08))
        risk.fill(False)
    elif kind == "obstacle":
        risk &= gap <= np.maximum(13.3, 5.0 + 1.95 * speed)
        hold = risk & (speed <= 1.0)
        required_brake = (speed ** 2 / (2 * np.maximum(1., gap - 7.5)) - .6) / 5.0
        obstacle_target = -np.clip(required_brake, .05, .8)
        obstacle_target[hold] = -.28
        target = np.where(risk, np.clip(np.minimum(original, obstacle_target), -.82, 0.), target)
        weight += 2. * risk + 3. * hold
    elif kind == "pedestrian":
        risk &= gap < 19.0
        next_frames = int(round(.45 / float(data["dt_s"])))
        imminent = np.logical_or.reduce([np.r_[risk[i:], np.zeros(i, dtype=bool)]
                                         for i in range(min(next_frames + 1, len(risk)))])
        brake_floor = np.where(speed <= .8, .27, .14)
        target = np.where(imminent, np.minimum(original, -brake_floor), target)
        weight += 5. * risk + 2. * (imminent & ~risk)
    elif kind == "lead":
        risk &= (gap < 8.) & (speed > data["actor_speed"] + .6)
        target = np.where(risk, np.minimum(target, -.1), target)
        weight += risk
    else:
        raise ValueError(f"Unsupported replay type {kind!r}.")
    return target.astype(np.float32), weight, risk, hold


def metrics(sample, baseline, actions):
    kind, data, _ = sample
    target, weight, risk, hold = labels(kind, data, baseline)
    brake, throttle = actions[:, 2], actions[:, 1]
    risk_throttle = throttle[risk]
    return {"cost": float(np.average((throttle - brake - target) ** 2, weights=weight)),
            "peak_brake": float(brake.max()), "brake_ticks_above_10_percent": int((brake > .1).sum()),
            "risk_ticks": int(risk.sum()), "risk_accelerator_ticks": int((risk_throttle > .05).sum()),
            "peak_risk_accelerator": float(risk_throttle.max(initial=0.)),
            "hold_ticks": int(hold.sum()), "hold_brake_at_least_10_percent_ticks": int((hold & (brake >= .10)).sum()),
            "hold_accelerator_ticks": int((hold & (throttle > .05)).sum()),
            "mean_accelerator": float(throttle.mean()),
            "maximum_steering_difference": float(np.abs(actions[:, 0] - baseline[:, 0]).max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--regularization", type=float, nargs="+", default=[.08, .24, .65])
    args = parser.parse_args()
    if args.steps < 40 or min(args.regularization) < 0:
        parser.error("Train for at least 40 steps with nonnegative regularization.")
    torch.set_num_threads(1)
    torch.manual_seed(78411)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    active = SemanticDriver(args.checkpoint, "cpu", load_perception=False).policy
    if active.pedal_hazard is None or active.pedal_recovery is not None:
        parser.error("Start with a voxel hazard policy without pedal recovery.")
    extended = SemanticPedalPolicy(corridor_context=True, motion_context=True, yield_history=True,
                                  steering_context=True, regen_context=True, lane_pose_context=True,
                                  voxel_lane_context=True, steering_limit=active.steering_limit,
                                  pedal_speed_context=True, pedal_hazard_context=True, pedal_recovery_context=True)
    missing = extended.load_state_dict(active.state_dict(), strict=False)
    assert not missing.unexpected_keys and all(name.startswith("pedal_recovery.") for name in missing.missing_keys)
    branch = extended.pedal_recovery
    driver = SemanticDriver(args.checkpoint, "cpu")
    driver.policy = extended.eval()
    cases = json.loads(args.dataset.read_text())
    baseline, samples, batches = {}, {}, []
    for name, case in cases.items():
        sample = prepare(case, driver)
        samples[name] = sample
        inputs, logits, actions = replay(driver, sample)
        baseline[name] = actions
        print(name, case["split"], metrics(sample, actions, actions), flush=True)
        if case["split"] == "train":
            target, weight, _, _ = labels(*sample[:2], actions)
            batches.append(tuple(torch.from_numpy(values) for values in (inputs, logits, target, weight)))
    inputs, logits, target, weight = (torch.cat(column) for column in zip(*batches, strict=True))
    args.output.mkdir(parents=True, exist_ok=False)
    payload["pedal_recovery_context"] = PEDAL_RECOVERY_CONTEXT
    report = {"method": "antithetic policy gradient on recorded 3D observations", "training_ticks": len(inputs),
              "baseline": {name: metrics(sample, baseline[name], baseline[name]) for name, sample in samples.items()},
              "rounds": []}
    rounds = sorted(set((max(20, args.steps // 3), max(30, args.steps * 2 // 3), args.steps)))
    for rank, regularization in enumerate(args.regularization):
        torch.manual_seed(78419)
        for layer in branch[::2]:
            layer.reset_parameters()
        torch.nn.init.zeros_(branch[-1].weight)
        torch.nn.init.zeros_(branch[-1].bias)
        optimizer = torch.optim.AdamW(branch.parameters(), lr=.0025, weight_decay=.002)
        for step in range(1, args.steps + 1):
            batch = torch.randint(len(inputs), (192,))
            correction = branch(inputs[batch])
            std = max(.025, .16 * (1 - step / args.steps))
            distribution = Normal(correction, std)
            noise = torch.randn(len(batch), 12) * std
            exploration = correction.detach() + torch.cat((noise, -noise), dim=1)
            throttle, brake = (logits[batch, None, :] + torch.stack((exploration, -exploration), dim=2)).tanh().unbind(2)
            command = (throttle - brake - .05).clamp(0., 1.) - (brake - throttle - .05).clamp(0., 1.)
            reward = -weight[batch, None] * (command - target[batch, None]).square() - regularization * exploration.square()
            advantage = reward - reward.mean(1, keepdim=True)
            loss = -(distribution.log_prob(exploration) * advantage).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step not in rounds:
                continue
            policies = (name for name, case in cases.items() if case["split"] != "train" or case.get("evaluate"))
            results = {name: metrics(samples[name], baseline[name], replay(driver, samples[name])[2]) for name in policies}
            filename = f"round-{rank}-{step}.pt"
            payload["policy"] = extended.state_dict()
            torch.save(payload, args.output / filename)
            row = {"file": filename, "step": step, "regularization": regularization, "results": results}
            report["rounds"].append(row)
            write_json(args.output / "training.json", report)
            print(filename, {name: [round(result["peak_brake"], 3), result["risk_accelerator_ticks"],
                                   result["hold_brake_at_least_10_percent_ticks"]] for name, result in results.items()},
                  flush=True)


if __name__ == "__main__":
    main()
