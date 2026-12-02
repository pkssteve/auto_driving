"""Learn a signed crossing response from camera-derived 3D observations."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch

from avlab.metrics import write_json
from avlab.semantic_labels import PEDESTRIAN
from avlab.semantic_world import (
    CROSSING_CORRECTION_BOUNDS, PEDAL_RECOVERY_CROSSING, PEDAL_RECOVERY_REPAIR, ReconstructedScene, SemanticDriver,
)


def crossing_phases(data):
    lateral = data['lateral']
    occupied = (data['gap'] > 0.) & (abs(lateral) <= 1.5)
    after = np.zeros_like(occupied)
    if occupied.any():
        start = np.flatnonzero(occupied)[-1] + 1
        after[start:start + round(1.4 / float(data['dt_s']))] = True
    return occupied, after


def training_targets(kind, data, actions):
    recorded = actions[:, 1] - actions[:, 2]
    required = recorded.copy()
    if kind == 'pedestrian':
        occupied, after = crossing_phases(data)
        weak_brake = occupied & (recorded > -.08)
        required[weak_brake] = -.12
        ready = after & (abs(data['lateral']) >= 1.95) & (data['measured_speed_mps'] <= 2.)
        required[ready] = np.maximum(recorded[ready], .18)
    return required, (required < recorded - .02), (required > recorded + .02)


def with_weak_exposure(sample):
    """Weaken one late, occupied exposure while retaining its preceding evidence."""
    kind, data, frames = sample
    occupied, _ = crossing_phases(data)
    ticks = list(frames)
    eligible = [tick for previous, tick in zip(ticks, ticks[1:]) if occupied[previous] and occupied[tick]]
    if not eligible:
        return None
    tick = eligible[-1]
    current = frames[tick]
    weakened = current.semantics.clone()
    weakened[PEDESTRIAN] //= 4
    revised = dict(frames)
    revised[tick] = ReconstructedScene(current.geometry, weakened, current.pedestrian_support // 4, current.lane_pose)
    return kind, data, revised


def metrics(sample, prior, actions, report_clip, measure):
    kind, data, _ = sample
    row = report_clip(sample, prior, actions, measure)
    if kind == 'pedestrian':
        occupied, _ = crossing_phases(data)
        first = np.flatnonzero(occupied)
        released = actions[first[-1] + 1:, 1] if first.size else actions[:0, 1]
        accelerated = np.flatnonzero(released > .05)
        row['release_delay_s'] = float(accelerated[0] * data['dt_s']) if accelerated.size else None
    if kind == 'lane':
        row['max_pedal_delta'] = float(abs(actions[:, 1:] - prior[:, 1:]).max(initial=0.))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'dataset', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=720)
    parser.add_argument('--augment-weak-exposure', action='store_true')
    args = parser.parse_args()
    if args.steps < 90:
        parser.error('Choose at least 90 optimization steps.')
    torch.set_num_threads(1)
    torch.manual_seed(44672)
    directory = Path(__file__).parent
    tape = runpy.run_path(str(directory / 'train-pedal-recovery.py'))
    review = runpy.run_path(str(directory / 'train-crossing-stop-pedals.py'))['report_clip']
    measure = runpy.run_path(str(directory / 'rebalance-pedal-recovery.py'))['measure']
    decode = runpy.run_path(str(directory / 'calibrate-pedal-blend.py'))['signed_command']
    solve = runpy.run_path(str(directory / 'learn-clear-road-repair.py'))['required_correction']
    model = SemanticDriver(args.checkpoint, 'cpu')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if payload.get('pedal_recovery_context') != PEDAL_RECOVERY_REPAIR:
        parser.error('Use a checkpoint with the existing positive-only pedal repair.')
    blend = model.policy.pedal_recovery
    cases = json.loads(args.dataset.read_text())
    samples, before, sources = {}, {}, []

    def add_training(sample, features, logits, actions, weight):
        inputs, raw = torch.from_numpy(features), torch.from_numpy(logits)
        original = blend(inputs).detach().flatten()
        target, must_brake, may_release = training_targets(*sample[:2], actions)
        sources.append((inputs, raw, original, torch.from_numpy(target), torch.from_numpy(must_brake),
                        torch.from_numpy(may_release), torch.full_like(original, weight)))

    augmented = 0
    for name, case in cases.items():
        sample = tape['prepare'](case, model)
        features, logits, actions = tape['replay'](model, sample)
        samples[name], before[name] = sample, actions
        if case['split'] == 'train':
            weight = float(case.get('weight', 1.))
            add_training(sample, features, logits, actions, weight)
            if args.augment_weak_exposure and sample[0] == 'pedestrian':
                modified = with_weak_exposure(sample)
                if modified is not None:
                    add_training(modified, *tape['replay'](model, modified), weight * .7)
                    augmented += 1
    if not sources:
        parser.error('Include training scenes with known crossing and preservation examples.')
    values = tuple(torch.cat(group) for group in zip(*sources, strict=True))
    inputs, raw, original, desired, braking, release, weights = values
    if not braking.any() or not release.any():
        parser.error('Include crossings with both weak braking and delayed release.')
    blend.crossing = blend.repair_network(inputs.shape[1]).eval()
    with torch.no_grad():
        blend.crossing[-1].weight.zero_()
        blend.crossing[-1].bias.zero_()
    initial = {key: value.clone() for key, value in blend.crossing.state_dict().items()}
    payload['pedal_recovery_context'] = PEDAL_RECOVERY_CROSSING
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {'braking_training_ticks': int(braking.sum()), 'release_training_ticks': int(release.sum()),
               'augmented_recordings': augmented,
               'baseline': {name: metrics(sample, before[name], before[name], review, measure)
                            for name, sample in samples.items()}, 'rounds': []}
    for trial, (protect, release_weight) in enumerate(((7., 0.), (9., 1.), (4., 2.4))):
        relevant = braking | release if release_weight else braking
        keep = (~relevant).nonzero().flatten()
        if not len(keep):
            parser.error('Include observations where the existing pedals should be preserved.')
        goals = solve(raw, original, desired, decode, bounds=CROSSING_CORRECTION_BOUNDS)
        groups = [(braking.nonzero().flatten(), 100, 2.5, False), (keep, 320, protect, True)]
        if release_weight:
            groups.append((release.nonzero().flatten(), 100, release_weight, False))
        blend.crossing.load_state_dict(initial)
        rng = torch.Generator().manual_seed(44679)
        optimizer = torch.optim.AdamW(blend.crossing.parameters(), lr=.002, weight_decay=.002)
        for step in range(1, args.steps + 1):
            losses = []
            for pool, count, strength, preserve in groups:
                index = pool[torch.randint(len(pool), (count,), generator=rng)]
                correction = blend.crossing(inputs[index]).flatten().clamp(*CROSSING_CORRECTION_BOUNDS)
                learned = decode(raw[index], original[index] + correction)
                if preserve:
                    loss = correction.square()
                else:
                    loss = (learned - desired[index]).square() + .13 * (correction - goals[index]).square()
                losses.append(strength * (weights[index] * loss).mean())
            optimizer.zero_grad(set_to_none=True)
            sum(losses).backward()
            optimizer.step()
            if step not in (args.steps // 3, args.steps * 2 // 3, args.steps):
                continue
            filename = f'round-{trial}-{step}.pt'
            payload['policy'] = model.policy.state_dict()
            torch.save(payload, args.output / filename)
            rows = {name: metrics(sample, before[name], tape['replay'](model, sample)[2], review, measure)
                    for name, sample in samples.items()}
            summary['rounds'].append({'file': filename, 'step': step, 'release_weight': release_weight, 'results': rows})
            write_json(args.output / 'training.json', summary)
            print(filename, {name: (row['occupied_positive_ticks'], row.get('release_delay_s'))
                             for name, row in rows.items() if cases[name]['split'] != 'train'}, flush=True)


if __name__ == '__main__':
    main()
