"""Shared supervision helpers for recorded pedestrian policy training."""

import torch

from avlab.semantic_labels import PEDESTRIAN


def pedestrian_centers(depth_cm, labels, scene):
    depth = depth_cm.float() / 100
    positions = scene.depth.origins + scene.depth.rays * depth.unsqueeze(-1)
    centers = torch.full((len(labels), 2), torch.nan)
    for i, frame in enumerate(labels):
        observed = positions[i][(frame == PEDESTRIAN) & (depth[i] >= 0.25) & (depth[i] < 35)]
        if len(observed) >= 3:
            centers[i] = observed[:, :2].median(0).values
    return centers


def project_pedestrian_reference(scene, depth, probabilities, view, mask, reference_depth=None):
    """Replace a single view's pedestrian evidence for training or offline comparison."""
    probabilities = probabilities.clone()
    probabilities[0, view, PEDESTRIAN].zero_()
    probabilities[0, view, :, mask] = 0
    probabilities[0, view, PEDESTRIAN, mask] = 1
    if reference_depth is not None:
        depth = depth.clone()
        depth[0, view][mask] = reference_depth[mask]
    confidence, labels = probabilities.max(2)
    return scene.project(depth, labels, confidence), scene.pedestrian_support(depth, probabilities)


@torch.inference_mode()
def reconstruct_sequence(scene, rgb, batch_size=12):
    fields = ([], [], [])
    for offset in range(0, len(rgb), batch_size):
        images = torch.from_numpy(rgb[offset:offset + batch_size].copy())
        estimate, likelihood = scene.surfaces(images)
        confidence, tags = likelihood.max(2)
        volumes = (scene.depth.reconstruct(estimate), scene.project(estimate, tags, confidence),
                   scene.pedestrian_support(estimate, likelihood))
        for target, volume in zip(fields, volumes):
            target.append(volume)
    return tuple(torch.cat(field) for field in fields)
