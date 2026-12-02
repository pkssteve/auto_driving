"""Probe whether reconstructed observations separate crossings from empty lanes."""

import argparse
import json
from math import ceil
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_labels import PEDESTRIAN
from avlab.semantic_world import SemanticDriver


def known_crossing(sample, horizon):
    kind, state, _ = sample
    occupied = (state["gap"] > 0) & (state["gap"] < 19) & (abs(state["lateral"]) <= 1.5)
    if kind != "pedestrian":
        return np.zeros_like(occupied)
    imminent = occupied.copy()
    for shift in range(1, min(len(occupied), 1 + round(horizon / float(state["dt_s"])))):
        imminent[:-shift] |= occupied[shift:]
    return imminent


def metrics(probability, truth, cutoff=.5):
    threshold = probability >= cutoff
    pos, neg = probability[truth], probability[~truth]
    pairs = pos[:, None] - neg[None]
    return {"exposures": len(truth), "positive": len(pos), "negative": len(neg),
            "true_positive": int((threshold & truth).sum()), "false_positive": int((threshold & ~truth).sum()),
            "auc": float(((pairs > 0).float() + .5 * (pairs == 0)).mean()) if pairs.numel() else None,
            "mean_positive_score": float(pos.mean()) if len(pos) else None,
            "mean_negative_score": float(neg.mean()) if len(neg) else None}


def fitting_bank(rows, feature):
    train = [row for row in rows.values() if row["split"] == "train"]
    return torch.cat([row[feature] for row in train]), torch.cat([row["truth"] for row in train])


def make_network(feature, source):
    if feature == "hidden":
        return nn.Linear(source.shape[1], 1)
    return nn.Sequential(
        nn.Conv2d(source.shape[1], 8, 5, stride=2, padding=2), nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.SiLU(),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(192, 16), nn.SiLU(), nn.Linear(16, 1),
    )


@torch.inference_mode()
def score(rows, probabilities, cutoff=.5):
    result = {name: metrics(probabilities[name], row["truth"], cutoff) for name, row in rows.items()}
    for split in ("train", "validation", "test"):
        names = [name for name, row in rows.items() if row["split"] == split]
        if names:
            result[split] = metrics(torch.cat([probabilities[k] for k in names]), torch.cat([rows[k]["truth"] for k in names]), cutoff)
    return result


def calibrated_cutoff(rows, probabilities, recall):
    values = [probabilities[key][row["truth"]] for key, row in rows.items() if row["split"] == "validation"]
    if not values or not sum(value.numel() for value in values):
        raise ValueError("Threshold comparison needs positive validation camera exposures.")
    baseline = torch.cat(values).sort(descending=True).values
    return float(baseline[ceil(recall * len(baseline)) - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("checkpoint", "dataset", "output"):
        parser.add_argument(f"--{opt}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--validation-recall", type=float,
                        help="Compare thresholds selected for the stated validation recall.")
    parser.add_argument("--align-history", action="store_true",
                        help="Also train with the previous scene translated by the measured ego displacement.")
    args = parser.parse_args()
    if args.steps < 40:
        parser.error("Choose at least 40 optimization steps.")
    if args.validation_recall is not None and not 0. < args.validation_recall <= 1.:
        parser.error("The validation recall should be above zero and at most one.")
    torch.set_num_threads(1)
    model = SemanticDriver(args.checkpoint, "cpu")
    if model.policy.crossing_lane is None:
        parser.error("The checkpoint must contain an existing crossing response.")
    scripts = Path(__file__).parent
    tape = runpy.run_path(str(scripts / "train-pedal-recovery.py"))
    maps = runpy.run_path(str(scripts / "train-crossing-lane.py"))["scene_maps"]
    latent = runpy.run_path(str(scripts / "train-crossing-gate-ppo.py"))["hidden_tracks"]
    align = runpy.run_path(str(scripts / "train-lead-motion.py"))["align_previous_scene"] if args.align_history else None
    tracks = json.loads(args.dataset.read_text())
    rows = {}
    anticipation = .40
    for name, spec in tracks.items():
        sample = tape["prepare"](spec, model)
        _, _, frames = sample
        ticks = sorted(frames)
        features, _, _ = tape["replay"](model, sample)
        hidden, _, _ = latent(sample, features, model, maps)
        picture = maps(sample)[ticks]
        semantic = torch.stack([frames[tick].semantics[PEDESTRIAN, 1:7, 18:42].amax(dim=0) for tick in ticks])
        pedestrian = torch.cat((picture[:, -1:], semantic.unsqueeze(1).float() / 255.), dim=1)
        history = torch.cat((pedestrian[:1], pedestrian[:-1]))
        with torch.no_grad():
            gate = model.policy.crossing_lane.response[-1](torch.from_numpy(hidden[ticks]))[:, 0]
        rows[name] = {"split": spec["split"], "truth": torch.from_numpy(known_crossing(sample, anticipation)[ticks]),
                      "hidden": torch.from_numpy(hidden[ticks]), "spatial": picture, "pedestrian": pedestrian,
                      "history": torch.cat((pedestrian, pedestrian - history), dim=1),
                      "baseline": ((gate + 3.) / 6.).clamp(0., 1.)}
        if align is not None:
            observations = sample[1]
            velocity = observations["measured_speed_mps"][ticks]
            distance = np.r_[0., .5 * (velocity[1:] + velocity[:-1]) * np.diff(ticks) * float(observations["dt_s"])]
            forward = torch.as_tensor(distance, dtype=history.dtype).repeat_interleave(history.shape[1])
            prior = align(history.flatten(0, 1), forward).reshape_as(history)
            rows[name]["aligned_history"] = torch.cat((pedestrian, pedestrian - prior), dim=1)
    result = {"checkpoint": str(args.checkpoint), "steps": args.steps, "anticipation_s": anticipation,
              "test_traces": [name for name, row in rows.items() if row["split"] == "test"], "modes": {}, "calibrated": {},
              "validation_recall_target": args.validation_recall}

    def record(name, probabilities):
        result["modes"][name] = score(rows, probabilities)
        if args.validation_recall is not None:
            cut = calibrated_cutoff(rows, probabilities, args.validation_recall)
            result["calibrated"][name] = {"probability_cutoff": cut, "cases": score(rows, probabilities, cut)}

    record("previous_confidence", {name: row["baseline"] for name, row in rows.items()})
    options = ("hidden", "spatial", "pedestrian", "history")
    if args.align_history:
        options += ("aligned_history",)
    for feature in options:
        train, truth = fitting_bank(rows, feature)
        pos, neg = (mask.nonzero().flatten() for mask in (truth, ~truth))
        if not len(pos) or not len(neg):
            parser.error("Training footage must contain both crossing and clear exposures.")
        torch.manual_seed(20349)
        rng = torch.Generator().manual_seed(20356)
        network = make_network(feature, train)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.003, weight_decay=.01)
        for _ in range(args.steps):
            sampled = torch.cat((pos[torch.randint(len(pos), (24,), generator=rng)],
                                 neg[torch.randint(len(neg), (24,), generator=rng)]))
            logits = network(train[sampled]).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, truth[sampled].float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            probabilities = {name: network(row[feature]).flatten().sigmoid() for name, row in rows.items()}
        record(feature, probabilities)
    write_json(args.output, result)
    print({name: {split: row[split] for split in ("validation", "test") if split in row}
           for name, row in result["modes"].items()}, flush=True)


if __name__ == "__main__":
    main()
