"""Learn gentler barrier settling and timely release after a crossing."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch

from avlab.metrics import write_json
from avlab.semantic_world import PEDAL_RECOVERY_REPAIR, PedalRecoveryBlend, SemanticDriver


def phases(kind, data, *, release_lateral_m=2.65):
    gap, lateral, velocity = (data[key] for key in ("gap", "lateral", "measured_speed_mps"))
    occupied = (gap > 0.) & (abs(lateral) <= 1.5)
    settling = (kind == "obstacle") & occupied & (gap <= 14.) & (velocity <= 1.25)
    released = np.zeros_like(occupied)
    if kind == "pedestrian" and occupied.any():
        last = np.flatnonzero(occupied)[-1]
        released = (np.arange(len(gap)) > last) & (abs(lateral) >= release_lateral_m) & (velocity < 2.35)
    return occupied, settling, released


def targets(kind, data, action, *, release_lateral_m=2.65, release_accelerator=.23):
    _, settling, released = phases(kind, data, release_lateral_m=release_lateral_m)
    current = action[:, 1] - action[:, 2]
    goal = np.where(settling, np.maximum(current, -.24), current)
    goal = np.where(released, np.maximum(goal, release_accelerator), goal)
    marked = (settling | released) & (goal - current > .016)
    return torch.from_numpy(goal), torch.from_numpy(marked)


def report_clip(sample, prior, actions, measure):
    kind, data, _ = sample
    occupied, settling, released = phases(kind, data)
    row = measure(kind, data, actions)
    row['settling_peak_brake'] = float(actions[settling, 2].max(initial=0.))
    row['released_mean_accelerator'] = float(actions[released, 1].mean()) if released.any() else None
    row['released_brake_ticks'] = int((actions[released, 2] > .10).sum())
    row['occupied_positive_ticks'] = int((occupied & (actions[:, 1] > .05)).sum())
    allowed = settling | released
    row['maximum_other_pedal_change'] = float(abs(actions[~allowed, 1:] - prior[~allowed, 1:]).max(initial=0.))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'dataset', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=660)
    parser.add_argument('--release-lateral-m', type=float, default=2.65,
                        help='Training-only clearance from the lane center for accelerating after a crossing.')
    parser.add_argument('--release-accelerator', type=float, default=.23,
                        help='Accelerator target in the cleared low-speed training frames.')
    args = parser.parse_args()
    if args.steps < 90:
        parser.error('Run at least 90 optimization steps.')
    if not (1.5 < args.release_lateral_m < 6. and 0. < args.release_accelerator <= 1.):
        parser.error('Choose a clearance outside the lane and a positive accelerator target at most 1.')
    torch.set_num_threads(1)
    torch.manual_seed(79155)
    path = Path(__file__).parent
    tape = runpy.run_path(str(path / 'train-pedal-recovery.py'))
    measure = runpy.run_path(str(path / 'rebalance-pedal-recovery.py'))['measure']
    decode = runpy.run_path(str(path / 'calibrate-pedal-blend.py'))['signed_command']
    solve = runpy.run_path(str(path / 'learn-clear-road-repair.py'))['required_correction']
    model = SemanticDriver(args.checkpoint, 'cpu')
    blend = model.policy.pedal_recovery
    if not isinstance(blend, PedalRecoveryBlend) or blend.repair is not None:
        parser.error('Provide a pedal blend without an existing repair head.')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cases = json.loads(args.dataset.read_text())
    samples, baseline, known = {}, {}, []
    for name, case in cases.items():
        sample = tape['prepare'](case, model)
        features, logits, commands = tape['replay'](model, sample)
        samples[name], baseline[name] = sample, commands
        if case['split'] == 'train':
            x, raw = torch.from_numpy(features), torch.from_numpy(logits)
            target, marked = targets(*sample[:2], commands, release_lateral_m=args.release_lateral_m,
                                     release_accelerator=args.release_accelerator)
            correction = solve(raw, blend(x).detach().flatten(), target, decode)
            known.append((x, correction, marked, torch.full_like(target, float(case.get('weight', 1.)))))
        print(name, report_clip(sample, commands, commands, measure), flush=True)
    x, target, marked, weight = (torch.cat(rows) for rows in zip(*known, strict=True))
    editing, preserving = marked.nonzero().flatten(), (~marked).nonzero().flatten()
    if not len(editing) or not len(preserving):
        parser.error('Supply both target corrections and preservation examples.')
    blend.repair = blend.repair_network(blend.weights[0].in_features).eval()
    initial = {name: value.clone() for name, value in blend.repair.state_dict().items()}
    payload['pedal_recovery_context'] = PEDAL_RECOVERY_REPAIR
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'training_ticks': len(x), 'target_ticks': len(editing), 'rounds': [],
              'release_lateral_m': args.release_lateral_m, 'release_accelerator': args.release_accelerator, 'baseline': {
        name: report_clip(sample, baseline[name], baseline[name], measure) for name, sample in samples.items()}}
    for run, guard in enumerate((3.5, 10.)):
        rng = torch.Generator().manual_seed(79157)
        blend.repair.load_state_dict(initial)
        optimizer = torch.optim.AdamW(blend.repair.parameters(), lr=.002, weight_decay=.002)
        for step in range(1, args.steps + 1):
            pos = editing[torch.randint(len(editing), (64,), generator=rng)]
            neg = preserving[torch.randint(len(preserving), (256,), generator=rng)]
            edit = blend.repair(x[pos]).flatten()
            keep = blend.repair(x[neg]).flatten()
            loss = (weight[pos] * (edit - target[pos]).square()).mean()
            loss += guard * (weight[neg] * (keep + .04).clamp_min(0.).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (args.steps // 3, args.steps * 2 // 3, args.steps):
                continue
            scores = {name: report_clip(sample, baseline[name], tape['replay'](model, sample)[2], measure)
                      for name, sample in samples.items()}
            filename = f'round-{run}-{step}.pt'
            payload['policy'] = model.policy.state_dict()
            torch.save(payload, args.output / filename)
            report['rounds'].append({'file': filename, 'step': step, 'results': scores})
            write_json(args.output / 'training.json', report)
            print(filename, {name: (round(row['settling_peak_brake'], 4), row['released_brake_ticks'])
                             for name, row in scores.items() if name.startswith(('barrier', 'crossing'))}, flush=True)


if __name__ == '__main__':
    main()
