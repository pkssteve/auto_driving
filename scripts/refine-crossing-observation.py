"""Fine-tune a trained crossing response for gaps in reconstructed scene observations."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver


def crossing_window(telemetry, lead_s):
    occupied = (abs(telemetry["lateral"]) <= 1.5) & (telemetry["gap"] > 0.)
    window = occupied.copy()
    lookahead = min(len(window) - 1, round(lead_s / float(telemetry["dt_s"])))
    for offset in range(1, lookahead + 1):
        window[:-offset] |= occupied[offset:]
    return window


def release_window(telemetry):
    group = np.flatnonzero(crossing_window(telemetry, 0.))
    release = np.zeros(len(telemetry["lateral"]), dtype=bool)
    if len(group):
        start = group[-1] + 1
        end = start + round(1.5 / float(telemetry["dt_s"]))
        release[start:end] = True
        release &= (abs(telemetry["lateral"]) >= 1.9) & (telemetry["measured_speed_mps"] < 2.)
        release &= (telemetry["gap"] > 0.) & (telemetry["gap"] < 19.)
    return release


def drop_crossing_exposures(sample, count, *, lead_s=0.):
    kind, telemetry, frames = sample
    if kind != "pedestrian":
        return None
    window = crossing_window(telemetry, lead_s)
    available = [tick for tick in frames if tick and window[tick]]
    if len(available) < count:
        return None
    missing = set(available[:count])
    return kind, telemetry, {tick: frame for tick, frame in frames.items() if tick not in missing}


def straight_through(value, limit):
    return value + (limit - value).detach()


def physical_pedal(readout, hidden, raw, offsets):
    gate, magnitude = readout(hidden).unbind(dim=1)
    scaled = (gate + 3.) / 6.
    confidence = straight_through(scaled, scaled.clamp(0., 1.))
    correction = offsets - 1.8 * confidence * magnitude.sigmoid()
    signed = (raw[:, 0] + correction).tanh() - (raw[:, 1] - correction).tanh()
    exact = signed.sign() * (signed.abs() - .05).clamp(0., 1.)
    return straight_through(signed, exact)


@torch.no_grad()
def features(driver, sample, replay, maps, *, train_response=False):
    recovery, raw, _ = (torch.from_numpy(array) for array in replay)
    policy = driver.policy
    crossing = policy.crossing_lane
    encoded = crossing.encoder(maps(sample))
    inputs = torch.cat((encoded, recovery), dim=1)
    hidden = inputs if train_response else crossing.response[:-1](inputs)
    return hidden, raw, policy.pedal_recovery(recovery).flatten()


def metric(sample, actions):
    kind, data, _ = sample
    inside = (abs(data["lateral"]) <= 1.5) & (data["gap"] > 0.)
    occupied = inside if kind == "pedestrian" else np.zeros(len(actions), dtype=bool)
    stop_window = ((data["measured_speed_mps"] <= 1.) & inside & (data["gap"] <= 13.3)
                   if kind == "obstacle" else np.zeros(len(actions), dtype=bool))
    exits = np.flatnonzero(occupied)
    release = None
    if len(exits):
        after = np.flatnonzero(actions[exits[-1] + 1:, 1] > .05)
        release = float(after[0] * data["dt_s"]) if len(after) else None
    return {"occupied_accelerator_ticks": int((occupied & (actions[:, 1] > .05)).sum()),
            "occupied_ticks": int(occupied.sum()),
            "hold_brake_ticks": int((stop_window & (actions[:, 2] >= .1)).sum()),
            "hold_accelerator_ticks": int((stop_window & (actions[:, 1] > .05)).sum()),
            "release_delay_s": release, "mean_brake": float(actions[:, 2].mean()),
            "mean_accelerator": float(actions[:, 1].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--omission-lead-s", type=float, default=0.,
                        help="Include this much time before a crossing in observation-dropout sampling.")
    parser.add_argument("--pre-entry-brake-s", type=float, default=0.,
                        help="Include imminent crossing ticks in the training-only brake objective.")
    parser.add_argument("--release-target", type=float, default=0.,
                        help="Training-only accelerator target after the pedestrian is clear.")
    parser.add_argument("--readouts-only", action="store_true",
                        help="Record the fitted tensors and metrics without writing full checkpoints.")
    parser.add_argument("--train-response", action="store_true",
                        help="Train both existing crossing response layers and keep the camera encoder fixed.")
    parser.add_argument("--also-occupied-omissions", action="store_true",
                        help="Add omissions during lane occupancy in addition to approach omissions.")
    args = parser.parse_args()
    if args.steps < 60:
        parser.error("Choose at least 60 refinement steps.")
    if not all(np.isfinite(value) and 0. <= value <= 2. for value in (args.omission_lead_s, args.pre_entry_brake_s)):
        parser.error("Choose lookahead intervals between zero and two seconds.")
    if not 0. <= args.release_target <= 1.:
        parser.error("The accelerator target must be between zero and one.")
    torch.set_num_threads(1)
    helper = Path(__file__).parent
    tape = runpy.run_path(str(helper / "train-pedal-recovery.py"))
    maps = runpy.run_path(str(helper / "train-crossing-lane.py"))["scene_maps"]
    driver = SemanticDriver(args.checkpoint, "cpu")
    if driver.policy.crossing_lane is None:
        parser.error("Use a trained lane-aware crossing checkpoint.")
    response = driver.policy.crossing_lane.response
    readout = response if args.train_response else response[-1]
    initial = {name: value.detach().clone() for name, value in readout.state_dict().items()}
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    specs = json.loads(args.dataset.read_text())
    traces, anchors, training = {}, {}, []
    for label, row in specs.items():
        original = tape["prepare"](row, driver)
        nominal = tape["replay"](driver, original)
        reference = torch.from_numpy(nominal[-1][:, 1] - nominal[-1][:, 2])
        traces[label] = {"ordinary": original}
        for count in (1, 2):
            if (missing := drop_crossing_exposures(original, count, lead_s=args.omission_lead_s)) is not None:
                traces[label][str(count)] = missing
            if args.also_occupied_omissions and args.omission_lead_s:
                occupied_omissions = drop_crossing_exposures(original, count)
                if occupied_omissions is not None and (missing is None or occupied_omissions[2].keys() != missing[2].keys()):
                    traces[label][f"occupied-{count}"] = occupied_omissions
        if row["split"] != "train":
            continue
        nominal_features = features(driver, original, nominal, maps, train_response=args.train_response)
        with torch.no_grad():
            torch.testing.assert_close(physical_pedal(readout, *nominal_features), reference, atol=2e-6, rtol=0.)
        weight = torch.full_like(reference, float(row.get("weight", 1.)))
        data = original[1]
        marked = (np.asarray(original[0] == "pedestrian") & crossing_window(data, args.pre_entry_brake_s)
                  & (data["gap"] > 0.) & (data["gap"] < 19.))
        marked = torch.from_numpy(marked)
        released = torch.zeros_like(marked)
        if args.release_target and original[0] == "pedestrian" and not row.get("preserve"):
            released = torch.from_numpy(release_window(data))
        if row.get("preserve"):
            marked.zero_()
        anchors[label] = int(marked.sum())
        training.append((*nominal_features, reference, weight, marked, torch.zeros_like(marked), released))
        for mode, variant in traces[label].items():
            if mode == "ordinary" or row.get("preserve"):
                continue
            replay = tape["replay"](driver, variant)
            otherwise = torch.from_numpy(replay[-1][:, 1] - replay[-1][:, 2])
            imitate = torch.where(marked, torch.minimum(reference, otherwise), otherwise)
            observed = features(driver, variant, replay, maps, train_response=args.train_response)
            training.append((*observed, imitate, weight, marked, marked, released))
    if not training or not any(anchors.values()):
        parser.error("Provide training recordings with at least one observed crossing.")

    hidden, raw, offsets, target, weights, occupied, missed, released = (
        torch.cat(column) for column in zip(*training, strict=True))
    guide = missed.nonzero().flatten()
    if not len(guide):
        parser.error("No eligible missing-exposure training ticks were found.")
    release_guide = released.nonzero().flatten()
    if args.release_target and not len(release_guide):
        parser.error("Provide training recordings in which the pedestrian left the lane.")
    args.output.mkdir(parents=True, exist_ok=False)

    def evaluate():
        return {label: {mode: metric(sample, tape["replay"](driver, sample)[-1])
                        for mode, sample in variants.items()} for label, variants in traces.items()}

    before = evaluate()
    report = {"before": before, "rounds": [], "anchors": anchors, "missing_training_ticks": len(guide),
              "dataset": str(args.dataset), "omission_lead_s": args.omission_lead_s,
              "pre_entry_brake_s": args.pre_entry_brake_s,
              "release_target": args.release_target, "release_training_ticks": len(release_guide),
              "train_entire_response": args.train_response,
              "also_occupied_omissions": args.also_occupied_omissions}
    for label, pressure in (("consistency", False), ("yield", True)):
        readout.load_state_dict(initial)
        optimizer = torch.optim.AdamW(readout.parameters(), lr=.00025, weight_decay=.001)
        rng = torch.Generator().manual_seed(77102)
        for step in range(1, args.steps + 1):
            ordinary = torch.randint(len(target), (192,), generator=rng)
            selected = torch.cat((ordinary, guide[torch.randint(len(guide), (128,), generator=rng)]))
            if len(release_guide):
                selected = torch.cat((selected, release_guide[torch.randint(len(release_guide), (64,), generator=rng)]))
            actions = physical_pedal(readout, hidden[selected], raw[selected], offsets[selected])
            goal = target[selected]
            if pressure:
                goal = torch.where(occupied[selected], goal.clamp(max=-.06), goal)
            if len(release_guide):
                goal = torch.where(released[selected], goal.clamp(min=args.release_target), goal)
            weight = weights[selected] * torch.where(missed[selected], 1.8, 1.)
            loss = (F.smooth_l1_loss(actions, goal, beta=.10, reduction="none") * weight).sum() / weight.sum()
            loss += .012 * sum((parameter - initial[name]).square().mean()
                               for name, parameter in readout.named_parameters() if name.endswith("weight"))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (args.steps // 2, args.steps):
                continue
            name = f"{label}-{step}"
            row = {}
            if args.readouts_only:
                row["name"] = name
                row["readout"] = {key: value.tolist() for key, value in readout.state_dict().items()}
            else:
                row["file"] = f"{name}.pt"
                payload["policy"] = driver.policy.state_dict()
                torch.save(payload, args.output / row["file"])
            metrics = evaluate()
            report["rounds"].append({**row, "metrics": metrics})
            write_json(args.output / "training.json", report)
            print(name, {key: {mode: measure["occupied_accelerator_ticks"] for mode, measure in rows.items()}
                         for key, rows in metrics.items() if specs[key]["kind"] == "pedestrian"}, flush=True)


if __name__ == "__main__":
    main()
