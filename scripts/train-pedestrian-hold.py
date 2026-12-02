"""Train the semantic pedal policy on approach, hold and release supervision."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.pedestrian_training import pedestrian_centers, reconstruct_sequence
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import (
    CORRIDOR_CONTEXT, DEPTH_REFINEMENT, MOTION_CONTEXT, PEDAL_DECODING, YIELD_FEATURE_COUNT, YIELD_HISTORY,
    SemanticDriver, SemanticPedalPolicy, decode_pedals, pedestrian_motion_features, semantic_metadata,
)
from avlab.surround import VOXEL_EDGE, _episode_directories, _save_checkpoint


ORDINARY, APPROACH, HOLD, RELEASE = range(4)
STAGES = ("ordinary", "approach", "hold", "release")


def crossing_states(centers, distance_shift, interval):
    x, y = centers.T
    x = x - distance_shift
    lateral = y.abs()
    lag = max(1, round(0.75 / interval))
    incoming = torch.zeros_like(lateral)
    incoming[lag:] = (lateral[:-lag] - lateral[lag:]) / (lag * interval)
    in_lane = (x > 1.5) & (x <= 18) & (lateral <= 1.45)
    approaching = ((x > 2.5) & (x <= 19.5) &
                   ((lateral <= 1.45) | ((lateral <= 3.5) & (incoming >= 0.22)) |
                    ((x < 13.5) & (lateral <= 2.6) & (incoming >= -0.25))))
    windows = torch.zeros_like(in_lane)
    for offset in range(1, min(len(x), round(2.25 / interval) + 1)):
        windows[offset:] |= in_lane[:-offset]
    cleared = windows & (x > 0.5) & (lateral >= 1.9) & (incoming < -0.3)
    return approaching, in_lane, cleared


def shift_forward(tensor, cells):
    if not cells:
        return tensor
    # The forward axis is the second-to-last dimension of all grids.
    return F.pad(tensor[..., cells:, :], (0, 0, 0, cells))


@torch.inference_mode()
def clip_examples(motion_driver, cruise_driver, folder, interval, training):
    images, nav, depth, classes = (np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                                   for name in ("camera", "nav", "depth_cm", "semantic"))
    if len({len(x) for x in (images, nav, depth, classes)}) != 1:
        raise ValueError(f"Misaligned recording at {folder}")
    velocity = torch.from_numpy(nav[:, 0].copy()).float()
    center = pedestrian_centers(torch.from_numpy(depth.copy()), torch.from_numpy(classes.copy()), motion_driver.scene)
    geometry, semantics, support = reconstruct_sequence(motion_driver.scene, images)
    indices = torch.arange(len(images))
    conditions = [(0, indices, velocity)]
    if torch.isfinite(center[:, 0]).any():
        for shift in (0, 7):
            for speed in (5.1, 0.12):
                conditions.append((shift, indices[::2], torch.full_like(velocity, speed / MAX_SPEED)))
    rows = []
    for shift, picks, speeds in conditions:
        approach, in_lane, clear = crossing_states(center, shift * VOXEL_EDGE[0], interval)
        state = torch.full((len(images),), ORDINARY, dtype=torch.long)
        moving = speeds * MAX_SPEED > 0.25
        state[approach & moving] = APPROACH
        state[in_lane & ~moving] = HOLD
        state[clear & ~moving] = RELEASE
        for mirrored in (False, True) if training else (False,):
            gr, se, pedestrian = (shift_forward(x, shift) for x in (geometry, semantics, support))
            if mirrored:
                gr, se, pedestrian = (x.flip(-1) for x in (gr, se, pedestrian))
            features = torch.cat([motion_driver.policy.encode_context(gr[b], se[b], speeds[b])
                                  for b in picks.split(24)])
            lag = max(1, round(.75 / interval))
            motion = pedestrian_motion_features(pedestrian[picks])
            have_history = picks >= lag
            recent = picks[have_history]
            if len(recent):
                elapsed = torch.full((len(recent),), lag * interval)
                travel = (speeds[recent] + speeds[recent - lag]) * MAX_SPEED * elapsed / 2
                motion[have_history] = pedestrian_motion_features(pedestrian[recent], pedestrian[recent - lag],
                                                                   elapsed_s=elapsed, travel_m=travel)
            original = motion_driver.policy.head(torch.cat((features, motion), dim=1))
            ordinary = cruise_driver.policy.head(features)
            phases = state[picks]
            signed = ordinary[:, 1] - ordinary[:, 2]
            signed = torch.where(phases == APPROACH, -0.58 - 0.44 * speeds[picks], signed)
            signed = torch.where(phases == HOLD, -0.46, signed)
            signed = torch.where(phases == RELEASE, signed.clamp_min(.44), signed)
            carried = (phases == HOLD) | (phases == RELEASE) | (
                (phases == APPROACH) & (picks >= lag) & approach[(picks - lag).clamp_min(0)])
            if training:
                carried |= (phases == ORDINARY) & (torch.rand(len(picks)) < .05)
                recent_pressure = .25 + torch.rand(len(picks)) * .65
                previous_pressure = recent_pressure * (.45 + torch.rand(len(picks)) * .55)
            else:
                recent_pressure = torch.full((len(picks),), .65)
                previous_pressure = torch.full((len(picks),), .40)
            history = torch.stack((previous_pressure * carried, recent_pressure * carried), dim=1)
            rows.append((torch.cat((features, motion, history), dim=1), ordinary[:, 0], signed, phases, original))
    return rows


def materialize(motion, cruise, paths, interval, train):
    samples = [row for directory in paths for row in clip_examples(motion, cruise, directory, interval, train)]
    return tuple(torch.cat(group) for group in zip(*samples))


def metrics(samples, raw_action):
    _, _, _, phases, baseline = samples
    action = decode_pedals(raw_action, signed=True)
    old = decode_pedals(baseline, signed=True)
    masks = [phases == phase for phase in range(len(STAGES))]
    checks = (action[:, 2] > .10, action[:, 2] > .10,
              (action[:, 1] <= .05) & (action[:, 2] > .10),
              (action[:, 1] > .05) & (action[:, 2] <= .10))
    report = {name: {"examples": int(mask.sum()), "count": int((mask & check).sum()),
                     "fraction": float(check[mask].float().mean()) if mask.any() else None}
              for name, mask, check in zip(STAGES, masks, checks)}
    report["ordinary"]["new_requests"] = int((masks[ORDINARY] & checks[0] & (old[:, 2] <= .10)).sum())
    return report


def save_candidate(policy, motion, output):
    _save_checkpoint({
        "metadata": semantic_metadata(), "scene": motion.scene.state_dict(), "policy": policy.state_dict(),
        "depth_refinement": DEPTH_REFINEMENT, "pedal_decoding": PEDAL_DECODING,
        "policy_context": CORRIDOR_CONTEXT, "motion_context": MOTION_CONTEXT, "yield_history": YIELD_HISTORY,
    }, output / "hold-pedals.pt")


def train(args, motion, train_samples, validation):
    policy = SemanticPedalPolicy(corridor_context=True, motion_context=True, yield_history=True)
    policy.encoder.load_state_dict(motion.policy.encoder.state_dict())
    policy.head[2].load_state_dict(motion.policy.head[2].state_dict())
    with torch.no_grad():
        policy.head[0].weight.zero_()
        policy.head[0].weight[:, :-YIELD_FEATURE_COUNT].copy_(motion.policy.head[0].weight)
        policy.head[0].bias.copy_(motion.policy.head[0].bias)
    optimizer = torch.optim.AdamW(policy.head.parameters(), lr=0.00055)
    pools = [torch.where(train_samples[3] == phase)[0] for phase in range(len(STAGES))]
    if not all(len(pool) for pool in pools) or not all((validation[3] == phase).any() for phase in range(len(STAGES))):
        raise ValueError("Training and validation must include an example of each driving phase.")
    report = {"training_examples": dict(zip(STAGES, map(len, pools))), "baseline": metrics(validation, validation[-1]),
              "recorded_period_s": args.recorded_period, "release_weight": args.release_weight, "epochs": []}
    weights = torch.tensor([1., 1.55, 1.55, args.release_weight])
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for normal in pools[ORDINARY][torch.randperm(len(pools[ORDINARY]))].split(72):
            i = torch.cat((normal, *(pool[torch.randint(len(pool), (14,))] for pool in pools[1:])))
            features, steer, signed, phases, _ = (x[i] for x in train_samples)
            raw = policy.head(features)
            errors = F.smooth_l1_loss(raw[:, 1] - raw[:, 2], signed, reduction="none", beta=.12)
            loss = 12 * F.smooth_l1_loss(raw[:, 0], steer, beta=.03)
            loss += (errors * weights[phases]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            current = metrics(validation, policy.head(validation[0]))
        row = {"epoch": epoch, **current}
        report["epochs"].append(row)
        score = 2.0 * current["ordinary"]["fraction"] + sum(
            (1.0 - current[name]["fraction"]) * weight for name, weight in (("approach", 1.5), ("hold", 1.7), ("release", 1.2))
        )
        if score < best:
            best = score
            report["selected_epoch"] = epoch
            save_candidate(policy, motion, args.output)
        write_json(args.output / "training.json", report)
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("motion-checkpoint", "ordinary-checkpoint", "train", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--recorded-period", type=float, default=.25)
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--release-weight", type=float, default=1.55)
    args = parser.parse_args()
    if not .05 <= args.recorded_period <= 1.5 or args.epochs < 1 or not .1 <= args.release_weight <= 10:
        parser.error("Use a valid sample period, positive epoch count and release weight between .1 and 10.")
    torch.set_num_threads(2)
    torch.manual_seed(37515)
    train_paths, val_paths = (_episode_directories(path) for path in (args.train, args.validation))
    if not train_paths or not val_paths or {p.name for p in train_paths} & {p.name for p in val_paths}:
        raise ValueError("Training and validation need distinct nonempty collections.")
    motion = SemanticDriver(args.motion_checkpoint, "cpu")
    ordinary = SemanticDriver(args.ordinary_checkpoint, "cpu")
    if not motion.policy.motion_context or motion.policy.yield_history or ordinary.policy.motion_context:
        raise ValueError("Use the earlier motion policy and the corridor policy as anchors.")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "configuration.json", {
        "train_seeds": [p.name for p in train_paths], "validation_seeds": [p.name for p in val_paths],
        "motion_checkpoint": str(args.motion_checkpoint), "ordinary_checkpoint": str(args.ordinary_checkpoint),
        "synthetic_speeds_mps": [5.1, .12], "longitudinal_shifts_m": [0, 7 * VOXEL_EDGE[0]],
    })
    train(args, motion, materialize(motion, ordinary, train_paths, args.recorded_period, True),
          materialize(motion, ordinary, val_paths, args.recorded_period, False))


if __name__ == "__main__":
    main()
