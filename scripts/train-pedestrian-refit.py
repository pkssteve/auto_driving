"""Refit the three-command policy with balanced pedestrian crossing examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.camera_rig import MODEL_Y_2025, policy_camera_names
from avlab.pedestrian_training import pedestrian_centers, project_pedestrian_reference, reconstruct_sequence
from avlab.route_control import MAX_SPEED
from avlab.semantic_labels import PEDESTRIAN
from avlab.semantic_world import (
    MOTION_FEATURE_COUNT, YIELD_FEATURE_COUNT, SemanticDriver, decode_pedals, pedestrian_motion_features,
    recent_brake_pressure,
)
from avlab.surround import VOXEL_EDGE, _episode_directories, _save_checkpoint


ROUTINE, APPROACH, OCCUPIED, CLEAR = range(4)
STAGES = ("routine", "approach", "occupied", "clear")
INTERVAL = 0.25
LAG = 3
LAUNCH_TARGET = 0.7


def phases(centers, speeds, shift, *, distance_curriculum=False):
    forward, lateral = centers.T
    forward = forward - shift * VOXEL_EDGE[0]
    visible = (forward > 2.0) & (forward <= 18)
    recent = torch.full_like(lateral, torch.nan)
    recent[LAG:] = lateral[:-LAG]
    incoming = (recent.abs() - lateral.abs()) > 0.20
    stop = speeds * MAX_SPEED < (0.85 if distance_curriculum else 0.3)
    corridor = visible & (lateral.abs() < 1.65)
    approaching = visible & ((lateral.abs() < 2.65) | (incoming & (lateral.abs() < 3.6)))
    held_recently = torch.zeros_like(stop)
    for age in range(1, 10):
        held_recently[age:] |= corridor[:-age]
    cleared = visible & (lateral.abs() > 2.0) & held_recently
    if distance_curriculum:
        approaching &= ~cleared
    state = torch.full_like(stop, ROUTINE, dtype=torch.long)
    state[approaching & ~stop] = APPROACH
    state[corridor & stop] = OCCUPIED
    state[cleared & stop] = CLEAR
    return state


def shift_forward(field, count):
    if count < 0:
        return F.pad(field[..., :count, :], (0, 0, -count, 0))
    return F.pad(field[..., count:, :], (0, 0, 0, count)) if count else field


@torch.inference_mode()
def make_examples(driver, baseline, routine, path, *, training, first_observation, distance_curriculum, anchor=None):
    rgb, nav, depth, semantics = (np.load(path / f"{name}.npy", mmap_mode="r")
                                 for name in ("camera", "nav", "depth_cm", "semantic"))
    velocity = torch.from_numpy(nav[:, 0].copy())
    reference_depth = torch.from_numpy(depth.copy())
    true_labels = torch.from_numpy(semantics.copy())
    center = pedestrian_centers(reference_depth, true_labels, driver.scene)
    contains_pedestrian = center[:, 0].isfinite().any()
    geometry, predicted, support = reconstruct_sequence(driver.scene, rgb)
    ready = torch.arange(len(rgb))
    scenarios = [(0, velocity, ready)]
    if contains_pedestrian:
        shifts = (-4, 0, 4, 7) if distance_curriculum else (0, 4, 7)
        staged_speeds = (5.1, 0.12, 0.55) if distance_curriculum else (5.1, 0.12)
        for shift in shifts:
            for speed in staged_speeds:
                scenarios.append((shift, torch.full_like(velocity, speed / MAX_SPEED), ready[::2]))
    alternatives = [(predicted, support)]
    if training and contains_pedestrian:
        pedestrian = true_labels == PEDESTRIAN
        confidence = torch.rand(len(rgb), 1, 1, 1) * 0.35 + 0.63
        corrected = torch.cat([
            driver.scene.project(dep.float().masked_fill(~mask, 6000) / 100,
                                 mask.long() * PEDESTRIAN, weights.expand_as(mask))[:, PEDESTRIAN]
            for dep, mask, weights in zip(reference_depth.split(12), pedestrian.split(12), confidence.split(12),
                                          strict=True)])
        true_volume = predicted.clone()
        true_volume[:, PEDESTRIAN] = corrected
        alternatives.append((true_volume, corrected))

    anchored = None
    if anchor is not None and not contains_pedestrian:
        anchor.reset()
        pedals = torch.from_numpy(np.stack([
            anchor(image.copy(), float(speed), time_s=index * INTERVAL)[0]
            for index, (image, speed) in enumerate(zip(rgb, velocity, strict=True))
        ]))
        longitudinal = pedals[:, 1] - pedals[:, 2]
        signed = longitudinal + 0.05 * longitudinal.sign()
        anchored = torch.stack((pedals[:, 0], signed.clamp_min(0), (-signed).clamp_min(0)), dim=1)

    for field, cue in alternatives:
        for shift, speeds, indices in scenarios:
            states = phases(center, speeds, shift, distance_curriculum=distance_curriculum)[indices]
            remaining = center[indices, 0] - shift * VOXEL_EDGE[0]
            distant = (remaining >= 11.5) & (remaining <= 17.5) & (states == APPROACH)
            for mirror in (False, True) if training and len(scenarios) > 1 else (False,):
                grids = [shift_forward(tensor, shift) for tensor in (geometry, field, cue)]
                if mirror:
                    grids = [grid.flip(-1) for grid in grids]
                geom, labels, motion_grid = grids
                features = torch.cat([driver.policy.encode_context(geom[part], labels[part], speeds[part])
                                      for part in indices.split(24)])
                motion = pedestrian_motion_features(motion_grid[indices])
                earlier = indices >= LAG
                current = indices[earlier]
                if len(current):
                    travel = (speeds[current] + speeds[current - LAG]) * (MAX_SPEED * INTERVAL * LAG / 2)
                    elapsed = torch.full_like(travel, INTERVAL * LAG)
                    motion[earlier] = pedestrian_motion_features(motion_grid[current], motion_grid[current - LAG],
                                                                elapsed_s=elapsed, travel_m=travel)
                if training and first_observation:
                    dropout = torch.tensor([0.3, 0.65, 0.45, 0.10])[states]
                    first_view = torch.rand(len(states)) < dropout
                    motion[first_view] = pedestrian_motion_features(motion_grid[indices[first_view]])
                carried = (states == OCCUPIED) | (states == CLEAR)
                recent = torch.full((len(indices),), 0.6)
                prior = torch.full_like(recent, 0.43)
                if training:
                    recent = torch.rand_like(recent) * 0.7 + 0.25
                    prior = recent * (torch.rand_like(recent) * 0.45 + 0.55)
                    carried |= (states == ROUTINE) & (torch.rand_like(recent) < 0.07)
                history = torch.stack((prior * carried, recent * carried), dim=1)
                inputs = torch.cat((features, motion, history), dim=1)
                normal = routine.policy.head(features) if anchored is None else anchored[indices]
                signed = normal[:, 1] - normal[:, 2]
                signed = torch.where(states == APPROACH, -0.82, signed)
                signed = torch.where(states == OCCUPIED, -0.55, signed)
                launch = LAUNCH_TARGET if distance_curriculum else 0.44
                signed = torch.where(states == CLEAR, signed.clamp_min(launch), signed)
                initial = baseline.policy.head(inputs) if anchored is None else anchored[indices]
                yield inputs, normal[:, 0], signed, states, initial, distant


def samples(driver, baseline, routine, paths, *, training, first_observation, distance_curriculum, staged=None, anchor=None):
    rows = [batch for path in paths for batch in make_examples(driver, baseline, routine, path, training=training,
                                                             first_observation=first_observation,
                                                             distance_curriculum=distance_curriculum, anchor=anchor)]
    if staged is not None:
        rows.extend(staged_examples(driver, baseline, staged))
    if not rows:
        raise ValueError("No recordings found.")
    return tuple(torch.cat(column) for column in zip(*rows, strict=True))


@torch.inference_mode()
def staged_examples(driver, baseline, folder):
    names = policy_camera_names(MODEL_Y_2025)
    view = names.index("front_main")
    targets = {"approach": (APPROACH, -0.82), "occupied": (OCCUPIED, -0.55), "clear": (CLEAR, LAUNCH_TARGET)}
    examples = sorted(folder.glob("*.npz"), key=lambda path: targets[path.stem.rsplit("-", 1)[-1]][0])
    if not examples:
        raise ValueError(f"No staged camera observations in {folder}.")
    previous = {}
    for path in examples:
        with np.load(path, allow_pickle=False) as data:
            pose = json.loads(data["metadata"].item())
            if tuple(pose["camera_names"]) != names:
                raise ValueError(f"Staged capture has the wrong camera order: {path}")
            depth, probabilities = driver.scene.surfaces(torch.from_numpy(data["rgb"]).unsqueeze(0))
            mask = torch.from_numpy(data["pedestrian_mask"])
            reference = torch.from_numpy(data["reference_depth_cm"].astype(np.float32)) / 100
        geometry = driver.scene.depth.reconstruct(depth)
        confidence, labels = probabilities.max(2)
        normal = driver.scene.project(depth, labels, confidence), driver.scene.pedestrian_support(depth, probabilities)
        supervised = project_pedestrian_reference(driver.scene, depth, probabilities, view, mask, reference)
        state, command = targets[pose["name"]]
        for mode, (semantic, cue) in enumerate((normal, supervised)):
            for mirrored in (False, True):
                grids = tuple(field.flip(-1) for field in (geometry, semantic, cue)) if mirrored else (geometry, semantic, cue)
                geom, semantics, support = grids
                key = (pose["seed"], mode, mirrored)
                # Only the matching occupied pose provides prior evidence for a clear sample.
                earlier = previous.get(key) if state == CLEAR else None
                if state == OCCUPIED:
                    previous[key] = support
                for speed_mps in ((4.6, 5.1, 5.6) if state == APPROACH else (0., 0.12, 0.55)):
                    speed = torch.tensor([speed_mps / MAX_SPEED])
                    features = driver.policy.encode_context(geom, semantics, speed)
                    if earlier is not None:
                        motion = pedestrian_motion_features(support, earlier, elapsed_s=torch.tensor([1.4]),
                                                            travel_m=torch.tensor([0.1]))
                    else:
                        motion = pedestrian_motion_features(support)
                    for pressure in ((0.0,) if state == APPROACH else (0.35, 0.60, 0.82)):
                        history = torch.tensor([[pressure * 0.8, pressure]])
                        inputs = torch.cat((features, motion, history), dim=1)
                        initial = baseline.policy.head(inputs)
                        yield (inputs, initial[:, 0], torch.tensor([command]), torch.tensor([state]), initial,
                               torch.tensor([state == APPROACH and pose["route_gap_m"] >= 11.5]))


def metrics(state, raw, anchor):
    action = decode_pedals(raw, signed=True)
    routine = decode_pedals(anchor, signed=True)
    brake = action[:, 2] > 0.1
    criteria = (brake, brake, brake & (action[:, 1] <= 0.05), ~brake & (action[:, 1] > 0.05))
    counts = {}
    for stage, index, flags in zip(STAGES, range(len(STAGES)), criteria, strict=True):
        mask = state == index
        counts[stage] = {"count": int(mask.sum()), "passes": int((flags & mask).sum())}
    counts["routine"]["new_brake_requests"] = int((brake & (routine[:, 2] <= 0.1) & (state == ROUTINE)).sum())
    return counts


def score(report, *, routine_penalty=1.5):
    routine = report["routine"]
    normal_penalty = routine["new_brake_requests"] / routine["count"]
    return sum(report[name]["passes"] / report[name]["count"] for name in STAGES[1:]) / 3 - routine_penalty * normal_penalty


def range_metrics(state, distant, raw):
    action = decode_pedals(raw, signed=True)
    launch = state == CLEAR
    return {"distant_approach": {"count": int(distant.sum()), "passes": int((distant & (action[:, 2] > 0.1)).sum())},
            "strong_launch": {"count": int(launch.sum()), "passes": int((launch & (action[:, 1] >= 0.4)).sum())}}


@torch.inference_mode()
def capture_replay(driver, anchor, rgb, ticks, speeds, dt):
    """Keep original capture cadence, model history and speeds on a recorded route."""
    driver.reset()
    anchor.reset()
    features, histories, reference, prior = [], [], [], []
    captures = dict(zip(ticks, rgb, strict=True))
    for tick, speed in enumerate(speeds):
        if tick in captures:
            image = captures[tick].copy()
            timestamp = tick * dt
            action, geometry, semantics = driver(image, float(speed), time_s=timestamp)
            teacher, anchor_geometry, anchor_semantics = anchor(image, float(speed), time_s=timestamp)
        else:
            action = driver.control(geometry, semantics, float(speed))
            teacher = anchor.control(anchor_geometry, anchor_semantics, float(speed))
        inputs = driver.policy.input_features(geometry.unsqueeze(0), semantics.unsqueeze(0),
                                               torch.tensor([speed]), driver.motion_features, driver.brake_history)
        features.append(inputs.squeeze(0))
        history = anchor.brake_history[0] if anchor.brake_history is not None else torch.zeros(YIELD_FEATURE_COUNT)
        histories.append(history.clone())
        reference.append(teacher)
        prior.append(action)
    return {"features": torch.stack(features), "anchor_history": torch.stack(histories),
            "teacher": torch.from_numpy(np.stack(reference)), "original": torch.from_numpy(np.stack(prior)),
            "ticks": set(ticks), "dt": dt}


def ordinary_replays(driver, anchor, paths):
    for path in paths:
        labels = np.load(path / "semantic.npy", mmap_mode="r")
        if (labels == PEDESTRIAN).any():
            continue
        rgb, nav = (np.load(path / f"{name}.npy", mmap_mode="r") for name in ("camera", "nav"))
        replay = capture_replay(driver, anchor, rgb, range(len(rgb)), nav[:, 0], INTERVAL)
        yield {**replay, "route": path.name, "scenario": path.resolve().parent.name}


def hard_replays(driver, routine, captures):
    for path in captures:
        with np.load(path, allow_pickle=False) as data:
            replay = capture_replay(driver, routine, data["rgb"], data["ticks"], data["speed"], float(data["dt_s"]))
        yield {**replay, "route": path.stem, "scenario": "lane"}


@torch.no_grad()
def replay_longitudinal(replay, head, pedals):
    """Evaluate the output layer with its own previous commands on a recorded route."""
    previous = recent = peak = 0.0
    last_capture = 0
    history = replay["features"].new_zeros(YIELD_FEATURE_COUNT)
    commands = []
    for tick, frame in enumerate(replay["features"]):
        if tick and tick in replay["ticks"]:
            recent = recent_brake_pressure(recent, peak, (tick - last_capture) * replay["dt"])
            history[0], history[1] = previous, recent
            peak = 0.0
            last_capture = tick
        inputs = torch.cat((frame[:-YIELD_FEATURE_COUNT], history))
        raw = pedals(head(inputs)).tanh()
        signed = raw[0] - raw[1]
        previous = float((-signed - 0.05).clamp(0, 1))
        peak = max(peak, previous)
        commands.append(signed)
    return torch.stack(commands)


def replay_brakes(replay, head, pedals):
    return (-replay_longitudinal(replay, head, pedals) - 0.05).clamp(0, 1)


def replay_metrics(replays, head, pedals):
    entries = []
    for replay in replays:
        brake = replay_brakes(replay, head, pedals)
        reference = replay["teacher"][:, 2]
        previous = replay["original"][:, 2]
        new = brake > 0.1
        expected = reference > 0.1
        entries.append({"route": replay["route"], "scenario": replay["scenario"], "frames": len(brake),
                        "anchor_brakes": int(expected.sum()), "previous_brakes": int((previous > 0.1).sum()),
                        "brakes": int(new.sum()), "extra_brakes": int((new & ~expected).sum()),
                        "missed_anchor_brakes": int((~new & expected).sum())})
    return entries


def train_preserved(args, driver, baseline, routine, train_paths, validation_paths, anchor):
    options = {"first_observation": True, "distance_curriculum": True}
    crossing = samples(driver, baseline, routine, train_paths, training=True, staged=args.staged_train, **options)
    validation = samples(driver, baseline, routine, validation_paths, training=False, **options)
    training_routes = list(ordinary_replays(driver, anchor, train_paths))
    hard_examples = list(hard_replays(driver, routine, args.routine_hard_capture))
    training_routes.extend(hard_examples)
    replay_validation = list(ordinary_replays(driver, anchor, validation_paths))
    if not training_routes or not replay_validation:
        raise ValueError("Routine preservation requires non-pedestrian recordings for both splits.")
    hidden = driver.policy.head[:2].requires_grad_(False)
    previous_head = driver.policy.head[2]
    pedals = torch.nn.Linear(previous_head.in_features, 2)
    with torch.no_grad():
        pedals.weight.copy_(previous_head.weight[1:])
        pedals.bias.copy_(previous_head.bias[1:])

    phase = crossing[3] != ROUTINE
    with torch.no_grad():
        crossing_hidden = hidden(crossing[0][phase])
        original = crossing[4][phase]
        # Preserve the current validated behavior while keeping the original phase supervision.
        crossing_target = 0.8 * (original[:, 1] - original[:, 2]) + 0.2 * crossing[2][phase]
        training_input = torch.cat([row["features"] for row in training_routes])
        history_input = torch.cat([torch.cat((row["features"][:, :-YIELD_FEATURE_COUNT], row["anchor_history"]), 1)
                                   for row in training_routes])
        routine_hidden = hidden(torch.cat((training_input, history_input)))
    teacher = torch.cat([row["teacher"] for row in training_routes]).repeat(2, 1)
    previous = torch.cat([row["original"] for row in training_routes]).repeat(2, 1)
    longitudinal = teacher[:, 1] - teacher[:, 2]
    routine_target = longitudinal + 0.05 * longitudinal.sign()
    no_brake = teacher[:, 2] <= 0.1
    hard_negatives = no_brake & (previous[:, 2] > 0.1)
    routine_weights = torch.where(hard_negatives, 3.0, 1.0)
    hard_names = {row["route"] for row in hard_examples}
    hard_route_frames = torch.cat([torch.full((len(row["features"]),), row["route"] in hard_names)
                                   for row in training_routes]).repeat(2)
    routine_weights[hard_route_frames] *= 4
    for replay in replay_validation + hard_examples:
        torch.testing.assert_close(replay_brakes(replay, hidden, pedals), replay["original"][:, 2],
                                   rtol=0, atol=2e-6)
    initial = replay_metrics(replay_validation, hidden, pedals)
    hard_before = replay_metrics(hard_examples, hidden, pedals)
    inputs, _, _, states, original_commands, distant = validation
    opening_inputs = inputs.clone()
    motion_start = inputs.shape[1] - YIELD_FEATURE_COUNT - MOTION_FEATURE_COUNT
    current_width = (MOTION_FEATURE_COUNT - 1) // 3
    opening_inputs[:, motion_start + current_width:-YIELD_FEATURE_COUNT] = 0
    with torch.no_grad():
        initial_opening = driver.policy.head(opening_inputs)
    before = metrics(states, original_commands, original_commands)
    distances_before = range_metrics(states, distant, original_commands)
    distances_before["distant_approach_without_history"] = range_metrics(states, distant, initial_opening)["distant_approach"]
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"initial": {"routine": initial, "pedestrian": before, "distance": distances_before,
                          "hard_capture": hard_before},
              "routine_training_routes": [row["route"] for row in training_routes],
              "validation_routes": [path.name for path in validation_paths],
              "routine_train_frames": len(training_input), "hard_negative_frames": int(hard_negatives.sum()) // 2,
              "hard_capture_train_frames": int(hard_route_frames.sum()) // 2,
              "trainable": "last two longitudinal output rows", "epochs": [], "selected_epoch": 0}
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    _save_checkpoint(payload, args.output / "pedestrian-preserve.pt")
    optimizer = torch.optim.AdamW(pedals.parameters(), lr=0.002)

    def routine_cost(entries):
        return sum((3 if row["scenario"] == "lane" else 1) * row["extra_brakes"]
                   + 1.5 * row["missed_anchor_brakes"] for row in entries)

    best = routine_cost(initial) + 0.2 * routine_cost(hard_before)
    for epoch in range(1, args.epochs + 1):
        routine_commands = pedals(routine_hidden).tanh()
        crossing_commands = pedals(crossing_hidden).tanh()
        routine_output = routine_commands[:, 0] - routine_commands[:, 1]
        crossing_output = crossing_commands[:, 0] - crossing_commands[:, 1]
        error = F.smooth_l1_loss(routine_output, routine_target, beta=0.15, reduction="none")
        extra_brake_margin = (-routine_output - 0.11).relu().square() * no_brake
        missed_brake_margin = (routine_output + 0.15).relu().square() * ~no_brake
        loss = ((error + 3 * extra_brake_margin + missed_brake_margin) * routine_weights).mean()
        loss = loss + 2.5 * F.smooth_l1_loss(crossing_output, crossing_target, beta=0.12)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            output = torch.cat((original_commands[:, :1], pedals(hidden(inputs)).tanh()), dim=1)
            opening = torch.cat((original_commands[:, :1], pedals(hidden(opening_inputs)).tanh()), dim=1)
        measured = metrics(states, output, original_commands)
        distances = range_metrics(states, distant, output)
        distances["distant_approach_without_history"] = range_metrics(states, distant, opening)["distant_approach"]
        routine_rows = replay_metrics(replay_validation, hidden, pedals)
        hard_rows = replay_metrics(hard_examples, hidden, pedals)
        preserved = (all(measured[name]["passes"] >= before[name]["passes"] - 1 for name in STAGES[1:])
                     and all(distances[name]["passes"] >= distances_before[name]["passes"] - 1 for name in distances))
        cost = routine_cost(routine_rows) + 0.2 * routine_cost(hard_rows)
        report["epochs"].append({"epoch": epoch, "loss": loss.item(), "routine_cost": cost,
                                 "pedestrian_preserved": preserved, "routine": routine_rows,
                                 "pedestrian": measured, "distance": distances, "hard_capture": hard_rows})
        if preserved and cost < best:
            best = cost
            report["selected_epoch"] = epoch
            with torch.no_grad():
                previous_head.weight[1:].copy_(pedals.weight)
                previous_head.bias[1:].copy_(pedals.bias)
            payload["policy"] = driver.policy.state_dict()
            _save_checkpoint(payload, args.output / "pedestrian-preserve.pt")
        if epoch == 1 or epoch % 10 == 0 or report["selected_epoch"] == epoch:
            print(f"epoch={epoch} routine_cost={cost} preserved={preserved} selected={report['selected_epoch']}", flush=True)
        write_json(args.output / "preservation-training.json", report)


def train(args, driver, baseline, routine, train_paths, validation_paths, anchor=None):
    train_data = samples(driver, baseline, routine, train_paths, training=True, first_observation=args.first_observation,
                         distance_curriculum=args.distance_curriculum, staged=args.staged_train, anchor=anchor)
    validation = samples(driver, baseline, routine, validation_paths, training=False, first_observation=False,
                         distance_curriculum=args.distance_curriculum, anchor=anchor)
    inputs, _, _, states, original, distant = validation
    if args.first_observation:
        first_inputs = inputs.clone()
        current_width = (MOTION_FEATURE_COUNT - 1) // 3
        brake_start = inputs.shape[1] - YIELD_FEATURE_COUNT
        motion_start = brake_start - MOTION_FEATURE_COUNT
        first_inputs[:, motion_start + current_width:brake_start] = 0
        with torch.no_grad():
            first_original = baseline.policy.head(first_inputs)
        if anchor is not None:
            first_original[states == ROUTINE] = original[states == ROUTINE]
    pools = [torch.where(train_data[3] == index)[0] for index in range(len(STAGES))]
    far_pool = torch.where(train_data[5])[0]
    base_report = metrics(states, original, original)
    if any(not len(pool) for pool in pools) or any(not group["count"] for group in base_report.values()):
        raise ValueError("Train and validation need examples of each phase.")
    if args.distance_curriculum and (not len(far_pool) or not distant.any()):
        raise ValueError("Distance training and validation need distant approaches.")
    report = {"train_routes": [path.name for path in train_paths],
              "validation_routes": [path.name for path in validation_paths],
              "train_counts": dict(zip(STAGES, map(len, pools), strict=True)),
              "first_observation_augmentation": args.first_observation,
              "distance_curriculum": args.distance_curriculum,
              "routine_anchor": str(args.routine_anchor) if args.routine_anchor else None,
              "staged_training_captures": sorted(p.name for p in args.staged_train.glob("*.npz")) if args.staged_train else [],
              "initial_policy_on_updated_vision": base_report, "epochs": []}
    if args.distance_curriculum:
        report["initial_distance_metrics"] = range_metrics(states, distant, original)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    optimizer = torch.optim.AdamW(driver.policy.head.parameters(), lr=0.0005 if args.distance_curriculum else 0.0008)
    phase_weights = torch.tensor([1.1, 1.5, 1.6, 1.2])
    if args.distance_curriculum:
        phase_weights[CLEAR] = 1.6
    if anchor is not None:
        phase_weights[ROUTINE] = 1.8
    best = float("-inf")
    for epoch in range(1, args.epochs + 1):
        for ordinary in pools[ROUTINE][torch.randperm(len(pools[ROUTINE]))].split(72):
            picks = [pool[torch.randint(len(pool), (28,))] for pool in pools[1:]]
            if args.distance_curriculum:
                picks[0][:14] = far_pool[torch.randint(len(far_pool), (14,))]
            indices = torch.cat((ordinary, *picks))
            features, steering, target, phase, _, _ = (column[indices] for column in train_data)
            output = driver.policy.head(features)
            predicted = output[:, 1] - output[:, 2]
            error = F.smooth_l1_loss(predicted, target, beta=0.12, reduction="none")
            loss = (error * phase_weights[phase]).mean() + 8 * F.smooth_l1_loss(output[:, 0], steering, beta=0.04)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            commands = driver.policy.head(inputs)
            measured = metrics(states, commands, original)
        measured_score = score(measured, routine_penalty=2.5 if anchor is not None else 1.5)
        row = {"epoch": epoch, "selection_score": measured_score, **measured}
        if args.first_observation:
            with torch.no_grad():
                first_commands = driver.policy.head(first_inputs)
                first = metrics(states, first_commands, first_original)
            opening = sum(first[name]["passes"] / first[name]["count"] for name in ("approach", "occupied")) / 2
            row["selection_score"] = 0.7 * measured_score + 0.3 * opening
            row["first_observation"] = first
        if args.distance_curriculum:
            distances = range_metrics(states, distant, first_commands if args.first_observation else commands)
            launch = range_metrics(states, distant, commands)["strong_launch"]
            distances["strong_launch"] = launch
            row["distance_metrics"] = distances
            far = distances["distant_approach"]
            row["selection_score"] = (0.55 * row["selection_score"] + 0.25 * far["passes"] / far["count"]
                                      + 0.20 * launch["passes"] / launch["count"])
        report["epochs"].append(row)
        print(row, flush=True)
        if row["selection_score"] > best:
            best = row["selection_score"]
            report["selected_epoch"] = epoch
            payload["policy"] = driver.policy.state_dict()
            _save_checkpoint(payload, args.output / "pedestrian-refit.pt")
        write_json(args.output / "policy-training.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "routine-checkpoint", "train", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--first-observation", action="store_true",
                        help="Train and select on crossing observations without earlier camera history.")
    parser.add_argument("--distance-curriculum", action="store_true", help="Emphasize distant approaches and launch.")
    parser.add_argument("--staged-train", type=Path, help="Prior staged full-camera diagnostic samples for training.")
    parser.add_argument("--routine-anchor", type=Path, help="Keep earlier controls on recordings without pedestrians.")
    parser.add_argument("--preserve-routine", action="store_true",
                        help="Refit only the pedal output rows using route-level ordinary replay.")
    parser.add_argument("--routine-hard-capture", type=Path, action="append", default=[],
                        help="Training-only empty-lane capture with a false brake from the prior policy.")
    args = parser.parse_args()
    if args.staged_train and not args.distance_curriculum:
        parser.error("--staged-train requires --distance-curriculum.")
    if args.preserve_routine and args.routine_anchor is None:
        parser.error("--preserve-routine requires --routine-anchor.")
    if args.routine_hard_capture and not args.preserve_routine:
        parser.error("--routine-hard-capture requires --preserve-routine.")
    torch.set_num_threads(2)
    torch.manual_seed(66025)
    train_paths, validation_paths = (_episode_directories(path) for path in (args.train, args.validation))
    if {p.name for p in train_paths} & {p.name for p in validation_paths}:
        raise ValueError("Training and validation routes overlap.")
    candidate = SemanticDriver(args.checkpoint, "cpu")
    baseline = SemanticDriver(args.checkpoint, "cpu")
    routine = SemanticDriver(args.routine_checkpoint, "cpu")
    if not candidate.policy.yield_history or candidate.scene.pedestrians is None or routine.policy.motion_context:
        raise ValueError("Use the pedestrian perception checkpoint and the earlier corridor policy.")
    anchor = SemanticDriver(args.routine_anchor, "cpu") if args.routine_anchor else None
    if args.preserve_routine:
        if not anchor.policy.yield_history:
            parser.error("The routine anchor must track recent brake pressure.")
        train_preserved(args, candidate, baseline, routine, train_paths, validation_paths, anchor)
    else:
        train(args, candidate, baseline, routine, train_paths, validation_paths, anchor)


if __name__ == "__main__":
    main()
