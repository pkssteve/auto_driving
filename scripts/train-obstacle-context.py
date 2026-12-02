"""Learn when to apply obstacle verification from reconstructed road-user evidence."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch

from avlab.foreground_surfaces import CONTEXTUAL_OBSTACLE_FUSION, VERIFIED_OBSTACLE_FUSION
from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver


@torch.inference_mode()
def encode(driver, images):
    scene, fusion = driver.scene, driver.scene.obstacle_fusion
    rows = []

    def record(module, inputs, context):
        original, calibrated, _, _ = inputs
        rows.append(module.surrounding_features(original, calibrated, context['pedestrian'], context['vehicle']))

    observer = fusion.register_forward_pre_hook(record, with_kwargs=True)
    try:
        for image in images:
            rgb = torch.from_numpy(image)[None]
            depth, probabilities = scene.surfaces(rgb)
            scene.surface_semantics(rgb, depth, probabilities, ground=driver.voxel_ground_projection)
    finally:
        observer.remove()
    if not rows:
        raise ValueError('Context training needs camera observations.')
    return torch.cat(rows).clone()


def recordings(paths):
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            yield from source['rgb']


@torch.inference_mode()
def strengths(model, records):
    votes = model(records).flatten().clamp(0., 1.)
    return {'exposures': len(votes), 'min': float(votes.min()), 'max': float(votes.max()), 'mean': float(votes.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for key in ('clear-recording', 'hazard-recording', 'validation-clear', 'validation-hazard'):
        parser.add_argument(f'--{key}', type=Path, action='append', required=True)
    parser.add_argument('--hazard-archive', type=Path, action='append', default=[])
    parser.add_argument('--steps', type=int, default=750)
    args = parser.parse_args()
    sources = (*args.clear_recording, *args.hazard_recording, *args.validation_clear, *args.validation_hazard)
    if args.steps < 90 or len({path.resolve() for path in sources}) != len(sources):
        parser.error('Choose at least 90 optimization steps and distinct camera recordings.')
    torch.set_num_threads(1)
    torch.manual_seed(42429)
    generator = torch.Generator().manual_seed(42437)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if payload.get('obstacle_voxel_fusion') != VERIFIED_OBSTACLE_FUSION:
        parser.error('Context training starts with a v3 obstacle verification checkpoint.')
    driver = SemanticDriver(args.checkpoint, 'cpu')
    clear = encode(driver, recordings(args.clear_recording))
    hazards = [encode(driver, recordings(args.hazard_recording))]
    sample_archive = runpy.run_path(str(Path(__file__).with_name('train-foreground-surfaces.py')))['recorded_samples']
    for path in args.hazard_archive:
        hazards.append(encode(driver, (rgb for rgb, _, _ in sample_archive(path, 12))))
    hazard = torch.cat(hazards)
    validation = {str(path): encode(driver, recordings([path])) for path in (*args.validation_clear, *args.validation_hazard)}
    model = driver.scene.obstacle_fusion.context_network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
    loss = torch.nn.functional.mse_loss
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {'clear_exposures': len(clear), 'hazard_exposures': len(hazard),
                'checkpoint': str(args.checkpoint), 'rounds': []}
    payload['obstacle_voxel_fusion'] = CONTEXTUAL_OBSTACLE_FUSION
    for step in range(1, args.steps + 1):
        empty = model(clear[torch.randint(len(clear), (64,), generator=generator)]).flatten()
        busy = model(hazard[torch.randint(len(hazard), (96,), generator=generator)]).flatten()
        objective = loss(empty, torch.full_like(empty, 1.15)) + 2. * loss(busy, torch.full_like(busy, -.25))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step not in (args.steps // 3, 2 * args.steps // 3, args.steps):
            continue
        filename = f'round-{step}.pt'
        payload['scene'].update({f'obstacle_fusion.verification_context.{key}': value
                                 for key, value in model.state_dict().items()})
        torch.save(payload, args.output / filename)
        row = {'file': filename, 'step': step, 'validation': {name: strengths(model, rows)
                                                               for name, rows in validation.items()}}
        settings['rounds'].append(row)
        write_json(args.output / 'training.json', settings)
        print(row, flush=True)


if __name__ == '__main__':
    main()
