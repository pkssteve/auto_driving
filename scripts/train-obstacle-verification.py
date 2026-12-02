"""Learn to attenuate obstacle evidence unsupported by synchronized CARLA depth and labels."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.foreground_surfaces import ADAPTIVE_OBSTACLE_FUSION, VERIFIED_OBSTACLE_FUSION
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER
from avlab.semantic_world import SemanticDriver


def native(root, excluded=(), *, held=False):
    poses = json.loads((root / 'capture.json').read_text())['poses']
    with np.load(root / 'supervision.npz', allow_pickle=False) as data:
        for pose, sample in zip(poses, zip(*(data[key] for key in ('rgb', 'depth_cm', 'semantic')), strict=True), strict=True):
            if (pose.get('replay_tick') in excluded) == held:
                yield sample


@torch.inference_mode()
def camera_evidence(driver, rgb, region):
    scene, fusion = driver.scene, driver.scene.obstacle_fusion
    images = torch.from_numpy(rgb)[None]
    inferred_depth, probabilities = scene.surfaces(images)
    staged = []
    handle = fusion.register_forward_pre_hook(lambda _, inputs: staged.append(tuple(item.clone() for item in inputs)))
    try:
        fused = scene.surface_semantics(images, inferred_depth, probabilities,
                                        ground=driver.voxel_ground_projection)[:, OBSTACLE]
    finally:
        handle.remove()
    (original, calibrated, geometry, road), = staged
    local = fusion.features(original, calibrated, geometry, road)
    active, features = fusion.verification_features(original, calibrated, fused, local)
    return active, features, fused[active].float(), region.expand_as(fused)[active]


@torch.inference_mode()
def materialize(driver, sample, region):
    rgb, depth, tags = sample
    active, features, confidence, inside = camera_evidence(driver, rgb, region)
    measured = torch.from_numpy(depth.astype(np.float32))[None].div(100).clamp(.25, MAX_DEPTH_METERS)
    target = torch.from_numpy(tags)[None].long()
    truth = driver.scene.project(measured, torch.where(target < len(CLASSES), target, OTHER))[:, OBSTACLE].gt(0)
    near_truth = F.max_pool3d(truth.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
    return features, confidence, inside, near_truth[active]


def camera_recordings(driver, paths, region, *, preserve):
    """Extract voxel evidence from recorded cameras with known scene conditions."""
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as capture:
            for rgb in capture['rgb']:
                _, features, confidence, inside = camera_evidence(driver, rgb, region)
                confirmed = inside if preserve else torch.zeros_like(inside)
                rows.append((features, confidence, inside, confirmed))
    return rows


@torch.inference_mode()
def assess(records, network=None, strength=1.):
    counts = {'unsupported_count': 0, 'unsupported_confidence': 0.,
              'supported_count': 0, 'supported_confidence': 0.}
    for features, confidence, region, confirmed in records:
        if network is not None:
            reduction = (strength * network(features).flatten()).clamp(0., .92)
            confidence = (confidence * (1. - reduction)).round()
        for key, marked in (('supported', region & confirmed), ('unsupported', region & ~confirmed)):
            selected = confidence[marked]
            counts[f'{key}_count'] += int((selected >= 36).sum())
            counts[f'{key}_confidence'] += float(selected.sum() / 255.)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for name in ('training-capture', 'validation-capture', 'train-recordings', 'validation-recordings'):
        parser.add_argument(f'--{name}', type=Path, action='append', required=True)
    parser.add_argument('--holdout-tick', type=int, action='append', default=[])
    parser.add_argument('--known-obstacle-capture', type=Path, action='append', default=[])
    parser.add_argument('--clear-camera-drive', type=Path, action='append', default=[],
                        help='Camera recordings from simulator trials with a confirmed clear corridor.')
    parser.add_argument('--preserve-camera-drive', type=Path, action='append', default=[],
                        help='Camera recordings whose existing obstacle evidence should be preserved.')
    parser.add_argument('--validation-camera-drive', type=Path, action='append', default=[])
    parser.add_argument('--steps', type=int, default=660)
    args = parser.parse_args()
    if args.steps < 90:
        parser.error('Run at least 90 optimization steps.')
    camera_drives = (*args.clear_camera_drive, *args.preserve_camera_drive, *args.validation_camera_drive)
    if len({path.resolve() for path in camera_drives}) != len(camera_drives):
        parser.error('Use separate camera recordings for each form of supervision and validation.')
    torch.set_num_threads(1)
    torch.manual_seed(27322)
    rng = torch.Generator().manual_seed(27325)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if payload.get('obstacle_voxel_fusion') != ADAPTIVE_OBSTACLE_FUSION:
        parser.error('Verification requires the adaptive obstacle voxel fusion checkpoint.')
    driver = SemanticDriver(args.checkpoint, 'cpu')
    fusion = driver.scene.obstacle_fusion
    scripts = Path(__file__).parent
    archive = runpy.run_path(str(scripts / 'train-foreground-surfaces.py'))['recorded_samples']
    x, y, z = runpy.run_path(str(scripts / 'diagnose-foreground.py'))['axes']('cpu')
    region = (((z >= -.5) & (z < 2.25))[:, None, None] &
              ((x >= 2.25) & (x < 18.))[:, None] & (abs(y) <= 1.5))
    train = [sample for path in args.training_capture for sample in native(path, args.holdout_tick)]
    validation = [sample for path in args.validation_capture for sample in native(path)]
    validation.extend(sample for path in args.training_capture for sample in native(path, args.holdout_tick, held=True))
    preservation = [sample for path in args.validation_recordings for sample in archive(path, 8)]
    training_archive = [sample for path in args.train_recordings for sample in archive(path, 8)]
    source_records = [(materialize(driver, sample, region), True) for sample in train]
    source_records.extend((materialize(driver, sample, region), False) for sample in training_archive)
    source_records.extend((materialize(driver, sample, region), False) for path in args.known_obstacle_capture
                          for sample in native(path))
    source_records.extend((row, True) for row in camera_recordings(driver, args.clear_camera_drive, region,
                                                                  preserve=False))
    source_records.extend((row, False) for row in camera_recordings(driver, args.preserve_camera_drive, region,
                                                                   preserve=True))
    rows = []
    for (features, confidence, inside, confirmed), targeted in source_records:
        edit = inside & ~confirmed & (confidence >= 28.) & targeted
        weight = 2.5 if targeted else 1.
        rows.append((features, edit, inside & confirmed, torch.full_like(confidence, weight)))
    inputs, edit, supported, weights = (torch.cat(group).clone() for group in zip(*rows, strict=True))
    positive, keep = edit.nonzero().flatten(), (~edit).nonzero().flatten()
    protected = supported.nonzero().flatten()
    if not len(positive) or not len(keep) or not len(protected):
        parser.error('Synchronized captures must provide both unsupported and confirmed near-field obstacles.')
    tests = {'native': [materialize(driver, row, region) for row in validation],
             'preserve': [materialize(driver, row, region) for row in preservation]}
    if args.validation_camera_drive:
        tests['camera_preserve'] = camera_recordings(driver, args.validation_camera_drive, region, preserve=True)
    before = {name: assess(records) for name, records in tests.items()}
    if not before['preserve']['supported_count']:
        parser.error('Validation recordings need confirmed near-field obstacles.')
    network = fusion.verification_network()
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.0015)
    args.output.mkdir(parents=True, exist_ok=False)
    payload['obstacle_voxel_fusion'] = VERIFIED_OBSTACLE_FUSION
    if 'camera_preserve' in before and not before['camera_preserve']['supported_confidence']:
        parser.error('Validation camera recordings must contain evidence in the corridor.')
    report = {'training_exposures': len(source_records), 'training_unsupported_voxels': len(positive),
              'training_preserved_voxels': len(keep), 'training_supported_voxels': len(protected),
              'clear_camera_drives': [str(path) for path in args.clear_camera_drive],
              'preserve_camera_drives': [str(path) for path in args.preserve_camera_drive],
              'validation_camera_drives': [str(path) for path in args.validation_camera_drive],
              'baseline': before, 'rounds': []}
    best_score = float('inf')
    for step in range(1, args.steps + 1):
        pos = positive[torch.randint(len(positive), (160,), generator=rng)]
        neg = keep[torch.randint(len(keep), (500,), generator=rng)]
        support = protected[torch.randint(len(protected), (180,), generator=rng)]
        marked, unchanged = network(inputs[pos]).flatten(), network(inputs[neg]).flatten()
        changed_loss = (weights[pos] * (marked - .87).square()).mean()
        keep_loss = (weights[neg] * (unchanged + .06).clamp_min(0.).square()).mean()
        protected_loss = (network(inputs[support]).flatten() + .12).clamp_min(0.).square().mean()
        loss = changed_loss + 6. * keep_loss + 18. * protected_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step not in (args.steps // 3, args.steps * 2 // 3, args.steps):
            continue
        for strength in (.12, .25, .50, .75, 1.):
            stats = {name: assess(records, network, strength) for name, records in tests.items()}
            hold = stats['preserve']['supported_confidence'] / before['preserve']['supported_confidence']
            camera_hold = (stats['camera_preserve']['supported_confidence'] /
                           before['camera_preserve']['supported_confidence'] if 'camera_preserve' in stats else 1.)
            score = stats['native']['unsupported_confidence'] + 15. * max(0., .98 - hold)
            row = {'step': step, 'strength': strength, 'support_retained': hold,
                   'camera_evidence_retained': camera_hold, 'score': score, **stats}
            report['rounds'].append(row)
            if hold >= .95 and camera_hold >= .98 and score < best_score:
                state = network.state_dict()
                for key in ('4.weight', '4.bias'):
                    state[key] = state[key] * strength
                payload['scene'].update({f'obstacle_fusion.verification.{key}': value for key, value in state.items()})
                pending = args.output / 'candidate.pending.pt'
                torch.save(payload, pending)
                pending.replace(args.output / 'candidate.pt')
                report['selected_step'] = step
                report['selected_strength'] = strength
                best_score = score
            print(row, flush=True)
        write_json(args.output / 'training.json', report)


if __name__ == '__main__':
    main()
