"""Learn a sparse residual pedal adjustment for confirmed false brakes."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch

from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import PEDAL_RECOVERY_REPAIR, PedalRecoveryBlend, SemanticDriver


@torch.no_grad()
def required_correction(raw, existing, target, decode, *, bounds=(0., .35)):
    """Find the bounded signed adjustment that approaches a training target."""
    low, high = (torch.full_like(target, limit) for limit in bounds)
    for _ in range(16):
        middle = (low + high) / 2.
        too_low = decode(raw, existing + middle) < target
        low = torch.where(too_low, middle, low)
        high = torch.where(too_low, high, middle)
    return high


@torch.no_grad()
def supervision(case, sample, features, raw, action, existing, decode):
    recorded = torch.from_numpy(action[:, 1] - action[:, 2])
    speed = torch.from_numpy(sample[1]["measured_speed_mps"]).to(recorded)
    permitted_brake = ((speed - MAX_SPEED - .08) * .26).clamp(0., .23)
    target = -permitted_brake
    marked = torch.zeros_like(target, dtype=torch.bool)
    if case.get("repair_false_brake"):
        if sample[0] != "lane":
            raise ValueError("A false-brake label requires a confirmed clear lane recording.")
        marked = recorded < target - .008
    target = torch.where(permitted_brake > 0., target, .015)
    correction = required_correction(raw, existing, target, decode)
    return features, correction, marked, torch.full_like(target, float(case.get("weight", 1.)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=740)
    args = parser.parse_args()
    if args.steps < 80:
        parser.error("Run at least 80 optimization steps.")
    torch.set_num_threads(1)
    torch.manual_seed(11639)
    directory = Path(__file__).parent
    tape = runpy.run_path(str(directory / "train-pedal-recovery.py"))
    measure = runpy.run_path(str(directory / "rebalance-pedal-recovery.py"))["measure"]
    decode = runpy.run_path(str(directory / "calibrate-pedal-blend.py"))["signed_command"]
    starting = SemanticDriver(args.checkpoint, "cpu")
    blend = starting.policy.pedal_recovery
    if not isinstance(blend, PedalRecoveryBlend) or blend.repair is not None:
        parser.error("Provide an existing pedal blend without a learned repair.")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cases = json.loads(args.dataset.read_text())
    samples, prior, batches, marked_ticks = {}, {}, [], {}
    for name, case in cases.items():
        sample = tape["prepare"](case, starting)
        observed, raw, action = tape["replay"](starting, sample)
        samples[name], prior[name] = sample, action
        if case["split"] == "train":
            features = torch.from_numpy(observed)
            with torch.no_grad():
                previous = blend(features).flatten()
            row = supervision(case, sample, features, torch.from_numpy(raw), action, previous, decode)
            batches.append(row)
            if case.get("repair_false_brake"):
                marked_ticks[name] = int(row[2].sum())
        print(name, measure(*sample[:2], action), flush=True)
    if not sum(marked_ticks.values()):
        parser.error("Supply clear-lane training recordings with false braking.")
    features, targets, mask, weights = (torch.cat(group) for group in zip(*batches, strict=True))
    edited = mask.nonzero().flatten()
    preserved = (~mask).nonzero().flatten()
    if not len(preserved):
        parser.error("Supply training recordings for preserved behavior.")
    width = blend.weights[0].in_features
    blend.repair = PedalRecoveryBlend.repair_network(width).eval()
    snapshot = {key: value.clone() for key, value in blend.repair.state_dict().items()}
    payload["pedal_recovery_context"] = PEDAL_RECOVERY_REPAIR
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"method": "supervised sparse residual calibration", "false_brake_ticks": marked_ticks,
              "training_ticks": len(features), "rounds": [],
              "baseline": {name: measure(*sample[:2], prior[name]) for name, sample in samples.items()}}
    for trial, guard in enumerate((3., 9.)):
        blend.repair.load_state_dict(snapshot)
        rng = torch.Generator().manual_seed(11651)
        optimizer = torch.optim.AdamW(blend.repair.parameters(), lr=.002, weight_decay=.002)
        for step in range(1, args.steps + 1):
            positive = edited[torch.randint(len(edited), (40,), generator=rng)]
            negative = preserved[torch.randint(len(preserved), (256,), generator=rng)]
            correction = blend.repair(features[positive]).flatten()
            idle = blend.repair(features[negative]).flatten()
            marked_loss = ((correction - targets[positive]).square() * weights[positive]).mean()
            preserved_loss = ((idle + .04).clamp_min(0.).square() * weights[negative]).mean()
            loss = marked_loss + guard * preserved_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step not in {args.steps // 3, args.steps * 2 // 3, args.steps}:
                continue
            scores = {}
            for name, sample in samples.items():
                output = tape["replay"](starting, sample)[2]
                row = measure(*sample[:2], output)
                row["maximum_pedal_difference"] = float(np.max(abs(output[:, 1:] - prior[name][:, 1:])))
                scores[name] = row
            filename = f"repair-{trial}-{step}.pt"
            payload["policy"] = starting.policy.state_dict()
            torch.save(payload, args.output / filename)
            report["rounds"].append({"file": filename, "step": step, "preservation_weight": guard, "results": scores})
            write_json(args.output / "training.json", report)
            print(filename, {name: row["peak_brake"] for name, row in scores.items() if name in marked_ticks}, flush=True)


if __name__ == "__main__":
    main()
