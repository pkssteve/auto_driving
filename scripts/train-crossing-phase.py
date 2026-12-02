"""Learn separate crossing brake and release corrections with pedestrian phase supervision."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_world import (
    CrossingPhaseResponse, PEDAL_RECOVERY_PHASE, PEDAL_RECOVERY_REPAIR, ReconstructedScene, SemanticDriver,
)


def mirrored(sample):
    """Reflect training observations and wheel telemetry about the ego centerline."""
    kind, data, frames = sample
    states = {**data, 'lateral': -data['lateral'], 'steering_angle_deg': -data['steering_angle_deg']}
    reflected = {}
    for tick, frame in frames.items():
        lane_pose = tuple(-value for value in frame.lane_pose) if frame.lane_pose is not None else None
        reflected[tick] = ReconstructedScene(
            frame.geometry.flip(-1), frame.semantics.flip(-1), frame.pedestrian_support.flip(-1), lane_pose,
        )
    return kind, states, reflected


def targets(sample, actions, phases):
    kind, data, _ = sample
    previous = actions[:, 1] - actions[:, 2]
    desired = previous.copy()
    if kind == 'pedestrian':
        occupied, after = phases(data)
        braking = occupied & (previous > -.08)
        release = after & (abs(data['lateral']) >= 1.90) & (data['measured_speed_mps'] <= 2.1)
        desired[braking] = -.14
        desired[release] = np.maximum(previous[release], .18)
    labels = np.column_stack((desired < previous - .02, desired > previous + .02)).astype(np.float32)
    return torch.from_numpy(desired), torch.from_numpy(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'dataset', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=750)
    args = parser.parse_args()
    if args.steps < 90:
        parser.error('Run at least 90 optimization steps.')
    torch.set_num_threads(1)
    torch.manual_seed(33017)
    directory = Path(__file__).parent
    history = runpy.run_path(str(directory / 'train-crossing-response.py'))
    tape = runpy.run_path(str(directory / 'train-pedal-recovery.py'))
    decode = runpy.run_path(str(directory / 'calibrate-pedal-blend.py'))['signed_command']
    measure = runpy.run_path(str(directory / 'rebalance-pedal-recovery.py'))['measure']
    review = runpy.run_path(str(directory / 'train-crossing-stop-pedals.py'))['report_clip']
    model = SemanticDriver(args.checkpoint, 'cpu')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if payload.get('pedal_recovery_context') != PEDAL_RECOVERY_REPAIR:
        parser.error('Provide a checkpoint with the original positive-only pedal repair.')
    blend = model.policy.pedal_recovery
    cases = json.loads(args.dataset.read_text())
    recordings, before, rows = {}, {}, []
    augmented = 0
    for name, config in cases.items():
        sample = tape['prepare'](config, model)
        features, raw, actions = tape['replay'](model, sample)
        recordings[name], before[name] = sample, actions
        if config['split'] != 'train':
            continue
        training = [(sample, features, raw, actions, 1.)]
        if sample[0] == 'pedestrian':
            reflected = mirrored(sample)
            training.append((reflected, *tape['replay'](model, reflected), .55))
            weakened = history['with_weak_exposure'](sample)
            if weakened is not None:
                training.append((weakened, *tape['replay'](model, weakened), .75))
        augmented += len(training) - 1
        for shot, cached, logits, outputs, weight in training:
            inputs = torch.from_numpy(cached)
            baseline = blend(inputs).detach().flatten()
            signed, phases = targets(shot, outputs, history['crossing_phases'])
            weights = torch.full_like(baseline, float(config.get('weight', 1.)) * weight)
            rows.append((inputs, torch.from_numpy(logits), baseline, signed, phases, weights))
    if not rows:
        parser.error('Training needs crossing and preservation examples.')
    inputs, raw, baseline, desired, phases, weights = (torch.cat(group) for group in zip(*rows, strict=True))
    brake = phases[:, 0].nonzero().flatten()
    launch = phases[:, 1].nonzero().flatten()
    keep = ~phases.bool().any(dim=1)
    protected = keep.nonzero().flatten()
    if not (len(brake) and len(launch) and len(protected)):
        parser.error('Provide observed weak braking, delayed launch, and ordinary driving.')
    blend.crossing_phase = CrossingPhaseResponse(inputs.shape[1]).eval()
    initial = {key: value.clone() for key, value in blend.crossing_phase.state_dict().items()}
    payload['pedal_recovery_context'] = PEDAL_RECOVERY_PHASE
    args.output.mkdir(parents=True, exist_ok=False)

    def assess(sample, reference, actions):
        return history['metrics'](sample, reference, actions, review, measure)

    report = {'braking_training_ticks': len(brake), 'release_training_ticks': len(launch),
              'preservation_training_ticks': len(protected), 'augmented_recordings': augmented,
              'baseline': {name: assess(sample, before[name], before[name]) for name, sample in recordings.items()},
              'rounds': []}
    for trial, (protect, release_weight) in enumerate(((4.5, .0), (5., .8), (3., 1.5))):
        blend.crossing_phase.load_state_dict(initial)
        rng = torch.Generator().manual_seed(33101)
        optimizer = torch.optim.AdamW(blend.crossing_phase.parameters(), lr=.0024, weight_decay=.002)
        groups = [(brake, 96, 2.2), (protected, 320, protect)]
        if release_weight:
            groups.append((launch, 96, release_weight))
        else:
            groups[1] = (torch.cat((protected, launch)), 320, protect)
        for step in range(1, args.steps + 1):
            terms = []
            for pool, size, strength in groups:
                index = pool[torch.randint(len(pool), (size,), generator=rng)]
                logits, correction = blend.crossing_phase.estimates(inputs[index])
                actual = decode(raw[index], baseline[index] + correction.flatten())
                goal = desired[index] if release_weight else torch.where(
                    phases[index, 1].bool(), decode(raw[index], baseline[index]), desired[index])
                expected = phases[index] if release_weight else phases[index] * logits.new_tensor((1., 0.))
                phase_loss = F.binary_cross_entropy_with_logits(logits, expected, reduction='none').mean(dim=1)
                terms.append(strength * (weights[index] * (.4 * phase_loss + 4. * (actual - goal).square())).mean())
            optimizer.zero_grad(set_to_none=True)
            sum(terms).backward()
            optimizer.step()
            if step not in (args.steps // 3, 2 * args.steps // 3, args.steps):
                continue
            filename = f'round-{trial}-{step}.pt'
            payload['policy'] = model.policy.state_dict()
            torch.save(payload, args.output / filename)
            scores = {name: assess(sample, before[name], tape['replay'](model, sample)[2])
                      for name, sample in recordings.items()}
            report['rounds'].append({'file': filename, 'step': step, 'release_weight': release_weight, 'results': scores})
            write_json(args.output / 'training.json', report)
            print(filename, {name: (row['occupied_positive_ticks'], row.get('release_delay_s'))
                             for name, row in scores.items() if cases[name]['split'] != 'train'}, flush=True)


if __name__ == '__main__':
    main()
