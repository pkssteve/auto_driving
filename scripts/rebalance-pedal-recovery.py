"""Fine-tune learned pedals for earlier yielding and clear-road propulsion."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.distributions import Normal
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import PEDAL_RECOVERY_BLEND, PedalRecoveryBlend, SemanticDriver


def signed(actions):
    return actions[:, 1] - actions[:, 2]


def pedestrian_window(data):
    gap, lateral = data["gap"], data["lateral"]
    occupied = (gap > 0) & (gap < 22.) & (abs(lateral) <= 1.5)
    horizon = min(len(gap), round(1.2 / float(data["dt_s"])) + 1)
    ahead = np.logical_or.reduce([np.r_[occupied[i:], np.zeros(i, dtype=bool)] for i in range(horizon)])
    approaching = ahead & ~occupied & (gap > 0) & (abs(lateral) <= 3.3)
    return occupied, approaching


def training_targets(kind, data, current, reference):
    """Use simulator actor positions to label training phases."""
    speed = data["measured_speed_mps"]
    candidate, teacher = signed(current), signed(reference)
    target = candidate.copy()
    weight = np.ones_like(target)
    if kind == "lane":
        # Restore useful propulsion while keeping the learned response to false brakes.
        target = np.where(teacher >= 0., teacher, np.maximum(candidate, 0.))
        overspeed = speed > MAX_SPEED + .08
        excess = speed[overspeed] - MAX_SPEED
        target[overspeed] = np.minimum(teacher[overspeed], np.maximum(-.24, .17 - .55 * excess))
        weight *= 1.8
        weight += 1.5 * ((teacher < -.08) & ~overspeed)
    elif kind == "pedestrian":
        occupied, approaching = pedestrian_window(data)
        # Use a longer look-ahead than the original occupied-lane objective.
        deceleration = speed**2 / (2. * np.maximum(.75, data["gap"] - 12.0))
        requested = np.clip((deceleration - .45) / 4.7, .14, .92)
        target = np.where(approaching, np.minimum(np.minimum(candidate, teacher), -requested), target)
        target = np.where(occupied, np.minimum(target, -.16), target)
        weight += 4.0 * occupied + 7.0 * approaching
    elif kind == "obstacle":
        weight *= 2.2
        # Preserve the previous recovery checkpoint through braking and the hold.
        hold = (speed <= 1.) & (data["gap"] > 0.) & (data["gap"] <= 13.3) & (abs(data["lateral"]) <= 1.5)
        target = np.where(hold, np.minimum(target, -.14), target)
        weight += 3.0 * hold
    elif kind == "lead":
        weight *= 2.0
    else:
        raise ValueError(f"Unsupported replay type {kind!r}.")
    return target.astype(np.float32), weight


def optional_mean(values):
    return float(values.mean()) if len(values) else None


def measure(kind, data, actions):
    throttle, brake = actions[:, 1], actions[:, 2]
    speed = data["measured_speed_mps"]
    result = {"ticks": len(throttle), "mean_accelerator": optional_mean(throttle), "peak_brake": float(brake.max())}
    if kind == "lane":
        normal = speed <= MAX_SPEED + .08
        result.update(normal_ticks=int(normal.sum()), normal_mean_accelerator=optional_mean(throttle[normal]),
                      normal_peak_brake=float(brake[normal].max(initial=0.)),
                      overspeed_mean_accelerator=optional_mean(throttle[~normal]))
    elif kind == "pedestrian":
        occupied, approach = pedestrian_window(data)
        after = (np.arange(len(occupied)) > np.flatnonzero(occupied)[-1]) if occupied.any() else ~occupied
        result.update(approach_ticks=int(approach.sum()), approach_mean_brake=optional_mean(brake[approach]),
                      approach_brake_impulse_s=float(brake[approach].sum() * data["dt_s"]),
                      occupied_ticks=int(occupied.sum()), occupied_accelerator_ticks=int((occupied & (throttle > .05)).sum()),
                      peak_occupied_accelerator=float(throttle[occupied].max(initial=0.)),
                      after_mean_accelerator=optional_mean(throttle[after]))
    elif kind == "obstacle":
        hold = (speed <= 1.) & (data["gap"] > 0.) & (data["gap"] <= 13.3) & (abs(data["lateral"]) <= 1.5)
        result.update(hold_ticks=int(hold.sum()), hold_accelerator_ticks=int((hold & (throttle > .05)).sum()),
                      hold_brake_ticks=int((hold & (brake >= .1)).sum()), hold_mean_brake=optional_mean(brake[hold]))
    else:
        near = (data["gap"] > 0.) & (data["gap"] < 12.) & (abs(data["lateral"]) <= 1.5)
        result.update(near_ticks=int(near.sum()), near_accelerator_ticks=int((near & (throttle > .05)).sum()))
    return result


def pairing(start, reference):
    """Require a shared frozen policy and perception before borrowing its actions."""
    for component in ("scene", "policy"):
        weights = start[component]
        earlier = reference[component]
        different = weights.keys() - earlier.keys()
        if ((component == "scene" and different) or any(not key.startswith("pedal_recovery.") for key in different)
                or any(key not in weights or not torch.equal(value, weights[key]) for key, value in earlier.items())):
            raise ValueError("Reference and recovery checkpoints must share the frozen model tensors.")


def blend_targets(kind, capture, reference):
    """Training preferences for holding, early yielding, and original propulsion."""
    target = np.zeros(len(reference), dtype=np.int64)
    if kind == "lane":
        clear = (signed(reference) >= 0.) & (capture["measured_speed_mps"] <= MAX_SPEED + .08)
        target[clear] = 2
    elif kind == "pedestrian":
        _, approaching = pedestrian_window(capture)
        target[approaching] = 1
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=680)
    parser.add_argument("--approach-checkpoint", type=Path, help="Learn to combine this earlier-yield proposal with the starting policy.")
    parser.add_argument("--blend-checkpoint", type=Path, help="Continue training the blend from this checkpoint.")
    args = parser.parse_args()
    if args.steps < 60:
        parser.error("Run at least 60 optimization steps.")
    torch.set_num_threads(1)
    torch.manual_seed(52285)
    helper = runpy.run_path(str(Path(__file__).with_name("train-pedal-recovery.py")))
    prepare, replay = (helper[name] for name in ("prepare", "replay"))
    payload, earlier = (torch.load(path, map_location="cpu", weights_only=True)
                        for path in (args.checkpoint, args.reference))
    pairing(payload, earlier)
    driver = SemanticDriver(args.checkpoint, "cpu")
    reference = SemanticDriver(args.reference, "cpu", load_perception=False)
    branch = driver.policy.pedal_recovery
    if branch is None or isinstance(branch, PedalRecoveryBlend) or reference.policy.pedal_recovery is not None:
        parser.error("Supply a recovery checkpoint and its reference before recovery.")
    blend = args.approach_checkpoint is not None
    if args.blend_checkpoint and not blend:
        parser.error("Continuing a blend requires its approach checkpoint.")
    if blend:
        proposed = torch.load(args.approach_checkpoint, map_location="cpu", weights_only=True)
        pairing(proposed, earlier)
        approach = SemanticDriver(args.approach_checkpoint, "cpu", load_perception=False).policy.pedal_recovery
        if approach is None or isinstance(approach, PedalRecoveryBlend):
            parser.error("The approach checkpoint must contain a single learned recovery module.")
        combined = PedalRecoveryBlend(branch[0].in_features)
        combined.hold.load_state_dict(branch.state_dict())
        combined.approach.load_state_dict(approach.state_dict())
        if args.blend_checkpoint:
            checkpoint = torch.load(args.blend_checkpoint, map_location="cpu", weights_only=True)
            pairing(checkpoint, earlier)
            previous = SemanticDriver(args.blend_checkpoint, "cpu", load_perception=False).policy.pedal_recovery
            if not isinstance(previous, PedalRecoveryBlend) or any(
                not torch.equal(value, previous.state_dict()[name]) for name, value in combined.state_dict().items()
                if not name.startswith("weights.")
            ):
                parser.error("The blend checkpoint must contain the same fixed recovery and approach weights.")
            combined.weights.load_state_dict(previous.weights.state_dict())
        combined.hold.requires_grad_(False)
        combined.approach.requires_grad_(False)
        branch = combined.eval()
        payload["pedal_recovery_context"] = PEDAL_RECOVERY_BLEND
    reference.policy.recovery_context_start = driver.policy.recovery_context_start
    initial = {name: value.clone() for name, value in branch.state_dict().items()}
    cases = json.loads(args.dataset.read_text())
    samples, originals, baseline, matrices = {}, {}, {}, []
    for name, case in cases.items():
        sample = prepare(case, driver)
        kind, capture, _ = sample
        x, raw, current = replay(driver, sample)
        ref_x, ref_raw, ref_action = replay(reference, sample)
        samples[name], originals[name] = sample, current
        baseline[name] = {"split": case["split"], "starting": measure(kind, capture, current),
                          "reference": measure(kind, capture, ref_action)}
        print(name, baseline[name], flush=True)
        if case["split"] == "train":
            target, weight = training_targets(kind, capture, current, ref_action)
            weight *= float(case.get("weight", 1.))
            # Include both brake-history trajectories for exposure to policy feedback.
            options = blend_targets(kind, capture, ref_action)
            matrices.extend(((x, raw, target, weight, options), (ref_x, ref_raw, target, .45 * weight, options)))
    inputs, logits, targets, weights, options = (torch.from_numpy(np.concatenate(values))
                                                 for values in zip(*matrices, strict=True))
    with torch.no_grad():
        anchor = driver.policy.pedal_recovery(inputs)
    driver.policy.pedal_recovery = branch
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"method": "antithetic replay policy gradient anchored to the previous recovery policy",
              "learned_blend": blend,
              "unique_training_ticks": len(inputs) // 2, "training_rows_with_alternate_history": len(inputs),
              "baseline": baseline, "rounds": []}
    checks = {args.steps // 4, args.steps // 2, args.steps}
    for trial, preservation in enumerate((.07, .25) if blend else (.12, .55)):
        branch.load_state_dict(initial)
        torch.manual_seed(52291)
        trainable = branch.weights if blend else branch
        optimizer = torch.optim.AdamW(trainable.parameters(), lr=.003 if blend else .0018, weight_decay=.0005)
        for step in range(1, args.steps + 1):
            batch = torch.randint(len(inputs), (256,))
            center = branch(inputs[batch])
            deviation = max(.028, .14 * (1. - step / args.steps))
            distribution = Normal(center, deviation)
            noise = torch.randn(len(batch), 12) * deviation
            alternatives = center.detach() + torch.cat((noise, -noise), dim=1)
            accelerator, brake = (logits[batch, None, :] + torch.stack((alternatives, -alternatives), dim=-1)).tanh().unbind(-1)
            pedal = (accelerator - brake - .05).clamp(0., 1.) - (brake - accelerator - .05).clamp(0., 1.)
            reward = (-weights[batch, None] * (pedal - targets[batch, None]).square()
                      - preservation * (alternatives - anchor[batch]).square())
            advantage = reward - reward.mean(1, keepdim=True)
            loss = -(distribution.log_prob(alternatives) * advantage).mean()
            if blend:
                preferences = F.cross_entropy(branch.weights(inputs[batch]), options[batch], reduction="none")
                loss += (.20 + preservation) * (preferences * weights[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step not in checks:
                continue
            results = {}
            for name, sample in samples.items():
                if cases[name]["split"] == "train" and not cases[name].get("evaluate"):
                    continue
                output = replay(driver, sample)[2]
                row = measure(*sample[:2], output)
                row["maximum_steering_difference"] = float(abs(output[:, 0] - originals[name][:, 0]).max())
                results[name] = row
            filename = f"round-{trial}-{step}.pt"
            payload["policy"] = driver.policy.state_dict()
            torch.save(payload, args.output / filename)
            report["rounds"].append({"file": filename, "step": step, "anchor_cost": preservation, "results": results})
            write_json(args.output / "training.json", report)
            focus = {name: results[name] for name in ("road35-holdout", "pedestrian-late-yield", "barrier-stop")
                     if name in results}
            print(filename, focus, flush=True)


if __name__ == "__main__":
    main()
