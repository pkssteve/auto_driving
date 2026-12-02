"""Calibrate a learned pedal blend against confirmed clear-road false brakes."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import PedalRecoveryBlend, SemanticDriver, decode_pedals


def signed_command(raw, correction):
    """Decode the two signed logits without changing the policy's pedal semantics."""
    opposite = torch.stack((correction, -correction), dim=-1)
    pedals = (raw + opposite).tanh()
    action = decode_pedals(F.pad(pedals, (1, 0)), signed=True)
    return action[..., 1] - action[..., 2]


def training_rows(case, sample, features, raw, commands, blend):
    inputs = torch.from_numpy(features)
    logits = torch.from_numpy(raw)
    gate_before = blend.weights(inputs).softmax(dim=1).detach()
    adjustments = blend.adjustments(inputs).detach()
    signed = torch.from_numpy(commands[:, 1] - commands[:, 2])
    mask = torch.zeros(len(inputs), dtype=torch.bool)
    if case.get("repair_false_brake"):
        if sample[0] != "lane":
            raise ValueError("False-brake labels require a confirmed clear lane recording.")
        speed = torch.from_numpy(sample[1]["measured_speed_mps"])
        mask = (speed <= MAX_SPEED + .08) & (signed < -.007)
    target = torch.where(mask, .025, signed)
    proposed = signed_command(logits[:, None, :], adjustments)
    specialist = (proposed - target[:, None]).square().argmin(dim=1)
    weights = torch.full_like(target, float(case.get("weight", 1.)))
    return inputs, logits, gate_before, adjustments, target, specialist, mask, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=540)
    args = parser.parse_args()
    if args.steps < 60:
        parser.error("Run at least 60 calibration steps.")
    torch.set_num_threads(1)
    torch.manual_seed(84291)
    directory = Path(__file__).parent
    helper = runpy.run_path(str(directory / "train-pedal-recovery.py"))
    measure = runpy.run_path(str(directory / "rebalance-pedal-recovery.py"))["measure"]
    driver = SemanticDriver(args.checkpoint, "cpu")
    blend = driver.policy.pedal_recovery
    if not isinstance(blend, PedalRecoveryBlend):
        parser.error("Calibration requires a learned pedal blend.")
    initial = {name: value.clone() for name, value in blend.weights.state_dict().items()}
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dataset = json.loads(args.dataset.read_text())
    samples, previous, rows, interventions = {}, {}, [], {}
    for name, case in dataset.items():
        sample = helper["prepare"](case, driver)
        features, raw, commands = helper["replay"](driver, sample)
        samples[name], previous[name] = sample, commands
        if case["split"] == "train":
            values = training_rows(case, sample, features, raw, commands, blend)
            rows.append(values)
            if case.get("repair_false_brake"):
                interventions[name] = int(values[-2].sum())
        print(name, case["split"], measure(*sample[:2], commands), flush=True)
    if not sum(interventions.values()):
        parser.error("Supply training recordings with observed false brakes to correct.")
    x, raw, prior, corrections, target, labels, repair, weights = (torch.cat(group) for group in zip(*rows, strict=True))
    hard = repair.nonzero().flatten()
    keep = (~repair).nonzero().flatten()
    if not len(keep):
        parser.error("Supply other control recordings to preserve the existing policy.")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"method": "supervised calibration of pedal mixture weights on fixed recordings",
              "false_brake_training_ticks": interventions, "total_training_ticks": len(x),
              "baseline": {name: measure(*sample[:2], previous[name]) for name, sample in samples.items()},
              "rounds": []}
    for trial, (lr, memory) in enumerate(((.002, .9), (.001, 2.4))):
        blend.weights.load_state_dict(initial)
        rng = torch.Generator().manual_seed(84293)
        optimizer = torch.optim.AdamW(blend.weights.parameters(), lr=lr, weight_decay=.001)
        for step in range(1, args.steps + 1):
            batch = keep[torch.randint(len(keep), (192,), generator=rng)]
            edit = hard[torch.randint(len(hard), (36,), generator=rng)]
            new = blend.weights(x[batch]).log_softmax(dim=1)
            kept_pedals = signed_command(raw[batch], (new.exp() * corrections[batch]).sum(dim=1))
            preserve = F.kl_div(new, prior[batch], reduction="none").sum(dim=1)
            original_cost = ((preserve + 6. * (kept_pedals - target[batch]).square()) * weights[batch]).mean()
            choices = blend.weights(x[edit])
            fixed_pedals = signed_command(raw[edit], (choices.softmax(dim=1) * corrections[edit]).sum(dim=1))
            repair_cost = .35 * F.cross_entropy(choices, labels[edit])
            repair_cost += 9. * (fixed_pedals - target[edit]).square().mean()
            loss = memory * original_cost + repair_cost
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step not in {args.steps // 4, args.steps // 2, args.steps}:
                continue
            scored = {}
            for name, sample in samples.items():
                actions = helper["replay"](driver, sample)[2]
                score = measure(*sample[:2], actions)
                score["maximum_steering_difference"] = float(abs(actions[:, 0] - previous[name][:, 0]).max())
                scored[name] = score
            filename = f"round-{trial}-{step}.pt"
            payload["policy"] = driver.policy.state_dict()
            torch.save(payload, args.output / filename)
            report["rounds"].append({"file": filename, "step": step, "preservation_weight": memory, "results": scored})
            write_json(args.output / "training.json", report)
            print(filename, {name: round(row["peak_brake"], 5) for name, row in scored.items()
                             if dataset[name].get("repair_false_brake")}, flush=True)


if __name__ == "__main__":
    main()
