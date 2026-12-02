"""Fit a crossing brake residual from lane and pedestrian evidence in reconstructed scenes."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_world import CROSSING_LANE_CONTEXT, PEDAL_RECOVERY_PHASE, CrossingLaneResponse, SemanticDriver


def braking_targets(sample, actions, *, preserve=False, anticipation_s=.40, approach_brake=.23):
    kind, telemetry, _ = sample
    prior = torch.from_numpy(actions[:, 1] - actions[:, 2])
    target = prior.clone()
    brake = np.zeros(len(prior), dtype=bool)
    if kind == "pedestrian" and not preserve:
        occupied = (abs(telemetry["lateral"]) <= 1.5) & (telemetry["gap"] > 0.)
        imminent = occupied.copy()
        for lead in range(1, min(len(imminent), round(anticipation_s / float(telemetry["dt_s"])) + 1)):
            imminent[:-lead] |= occupied[lead:]
        brake = imminent & (telemetry["gap"] > 0.) & (telemetry["gap"] < 19.) & (prior.numpy() > -.12)
        target[brake & occupied] = -.23
        target[brake & ~occupied] = -approach_brake
    return target, torch.from_numpy(brake)


def scene_maps(scene):
    _, telemetry, frames = scene
    exposures = torch.cat([
        CrossingLaneResponse.evidence(frame.semantics.unsqueeze(0), frame.pedestrian_support.unsqueeze(0))
        for frame in frames.values()
    ])
    mapping = np.searchsorted(list(frames), np.arange(len(telemetry["speed"])), side="right") - 1
    if min(mapping) < 0:
        raise ValueError("Every control tick requires a camera-derived scene.")
    return exposures[torch.from_numpy(mapping)]


def without_first_occupied_exposure(sample):
    """Hold the previous observation through one recorded crossing exposure."""
    kind, telemetry, frames = sample
    if kind != "pedestrian":
        return None
    occupied = (abs(telemetry["lateral"]) <= 1.5) & (telemetry["gap"] > 0.)
    first = next((tick for tick in frames if tick and occupied[tick]), None)
    if first is None:
        return None
    return kind, telemetry, {tick: frame for tick, frame in frames.items() if tick != first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=540)
    parser.add_argument("--temporal-weight", type=float, default=0.,
                        help="Penalize abrupt signed-pedal changes between consecutive braking targets.")
    parser.add_argument("--anticipation-s", type=float, default=.40,
                        help="Training lookahead for labelling an approaching crossing.")
    parser.add_argument("--approach-brake", type=float, default=.23,
                        help="Training brake target before the pedestrian reaches the lane.")
    parser.add_argument("--train-missing-exposure", action="store_true",
                        help="Augment crossings with one missing camera observation during occupancy.")
    args = parser.parse_args()
    if args.steps < 60:
        parser.error("Choose at least 60 optimization steps.")
    if not np.isfinite(args.temporal_weight) or args.temporal_weight < 0.:
        parser.error("The temporal weight must be finite and nonnegative.")
    if not np.isfinite(args.anticipation_s) or args.anticipation_s < 0.:
        parser.error("The anticipation interval must be finite and nonnegative.")
    if not 0. < args.approach_brake <= 1.:
        parser.error("The approach brake target must be positive and at most one.")
    torch.set_num_threads(1)
    torch.manual_seed(41221)
    scripts = Path(__file__).parent
    tape = runpy.run_path(str(scripts / "train-pedal-recovery.py"))
    crossing = runpy.run_path(str(scripts / "train-crossing-response.py"))
    score = runpy.run_path(str(scripts / "train-crossing-stop-pedals.py"))["report_clip"]
    measure = runpy.run_path(str(scripts / "rebalance-pedal-recovery.py"))["measure"]
    decode = runpy.run_path(str(scripts / "calibrate-pedal-blend.py"))["signed_command"]
    mirror = runpy.run_path(str(scripts / "train-crossing-phase.py"))["mirrored"]
    driver = SemanticDriver(args.checkpoint, "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if payload.get("pedal_recovery_context") != PEDAL_RECOVERY_PHASE or "crossing_lane_context" in payload:
        parser.error("Use a crossing phase checkpoint before addition of the lane-aware brake residual.")
    blend = driver.policy.pedal_recovery
    cases = json.loads(args.dataset.read_text())
    scenes, reference, rows = {}, {}, []
    missing_exposure_examples = 0

    def add_sample(scene, replay, strength, preserve):
        inputs, raw, actions = replay
        inputs = torch.from_numpy(inputs)
        offsets = blend(inputs).detach().flatten()
        target, brake = braking_targets(scene, actions, preserve=preserve, anticipation_s=args.anticipation_s,
                                        approach_brake=args.approach_brake)
        weights = torch.full_like(target, strength)
        rows.append((scene_maps(scene), inputs, torch.from_numpy(raw), offsets, target, brake, weights))

    for name, spec in cases.items():
        scene = tape["prepare"](spec, driver)
        replay = tape["replay"](driver, scene)
        scenes[name], reference[name] = scene, replay[-1]
        if spec["split"] == "train":
            weight = float(spec.get("weight", 1.))
            preserve = spec.get("preserve", False)
            add_sample(scene, replay, weight, preserve)
            if scene[0] == "pedestrian":
                reflected = mirror(scene)
                add_sample(reflected, tape["replay"](driver, reflected), .65 * weight, preserve)
                if args.train_missing_exposure and not preserve:
                    missing = without_first_occupied_exposure(scene)
                    if missing is not None:
                        add_sample(missing, tape["replay"](driver, missing), .75 * weight, False)
                        missing_exposure_examples += 1

    if not rows:
        parser.error("Provide training recordings for crossing and preservation.")
    maps, context, raw, offsets, goals, marked, weights = (torch.cat(column) for column in zip(*rows, strict=True))
    brake, preserve = (mask.nonzero().flatten() for mask in (marked, ~marked))
    if not len(brake) or not len(preserve):
        parser.error("Training needs braking and preservation examples.")
    neighboring = []
    start = 0
    for row in rows:
        braking_mask = row[-2]
        neighboring.append((braking_mask[:-1] & braking_mask[1:]).nonzero().flatten() + start)
        start += len(braking_mask)
    transitions = torch.cat(neighboring)
    if args.temporal_weight and not len(transitions):
        parser.error("Temporal training needs consecutive braking targets in a recording.")
    module = CrossingLaneResponse(context.shape[1])
    initial = {key: value.clone() for key, value in module.state_dict().items()}
    file_fields = {"braking_ticks": len(brake), "preservation_ticks": len(preserve),
                   "temporal_weight": args.temporal_weight, "braking_transitions": len(transitions),
                   "missing_exposure_examples": missing_exposure_examples,
                   "anticipation_s": args.anticipation_s, "approach_brake": args.approach_brake, "variants": []}
    args.output.mkdir(parents=True, exist_ok=False)
    payload["crossing_lane_context"] = CROSSING_LANE_CONTEXT

    def metric(name, actions):
        return crossing["metrics"](scenes[name], reference[name], actions, score, measure)

    file_fields["baseline"] = {name: metric(name, actions) for name, actions in reference.items()}
    for tag, preservation in (("balanced", 4.0), ("protected", 8.0)):
        module.load_state_dict(initial)
        optimizer = torch.optim.AdamW(module.parameters(), lr=.002, weight_decay=.002)
        rng = torch.Generator().manual_seed(51220)
        transition_rng = torch.Generator().manual_seed(51221)
        for step in range(1, args.steps + 1):
            positive = brake[torch.randint(len(brake), (24,), generator=rng)]
            negative = preserve[torch.randint(len(preserve), (56,), generator=rng)]
            index = torch.cat((positive, negative))
            volume = maps[index].clone()
            faded = torch.rand(len(index), generator=rng) < .18
            volume[faded, 1] *= .25
            current = context[index].clone()
            current[torch.rand(len(index), generator=rng) < .12] *= .20
            confidence, offset = module.estimates(module.encoder(volume), current)
            requested = decode(raw[index], offsets[index] + offset)
            gate_loss = F.binary_cross_entropy_with_logits(confidence, marked[index].float(), reduction="none")
            error = (requested - goals[index]).square()
            weight = weights[index] * torch.where(marked[index], 2.2, preservation)
            loss = (weight * (.38 * gate_loss + 6. * error)).mean()
            if args.temporal_weight:
                earlier = transitions[torch.randint(len(transitions), (32,), generator=transition_rng)]
                consecutive = torch.cat((earlier, earlier + 1))
                _, correction = module.estimates(module.encoder(maps[consecutive]), context[consecutive])
                pedals = decode(raw[consecutive], offsets[consecutive] + correction)
                before, after = pedals.chunk(2)
                expected_change = goals[earlier + 1] - goals[earlier]
                loss += args.temporal_weight * ((after - before - expected_change).square() * weights[earlier]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (args.steps // 2, args.steps):
                continue
            name = f"{tag}-{step}.pt"
            path = args.output / name
            payload["policy"] = {**driver.policy.state_dict(),
                                 **{f"crossing_lane.{key}": value for key, value in module.state_dict().items()}}
            torch.save(payload, path)
            assessed = SemanticDriver(path, "cpu", load_perception=False)
            metrics = {label: metric(label, tape["replay"](assessed, scene)[-1]) for label, scene in scenes.items()}
            file_fields["variants"].append({"file": name, "metrics": metrics})
            write_json(args.output / "training.json", file_fields)
            print(name, {key: (row["occupied_positive_ticks"], row.get("release_delay_s"))
                         for key, row in metrics.items() if cases[key]["split"] != "train"}, flush=True)


if __name__ == "__main__":
    main()
