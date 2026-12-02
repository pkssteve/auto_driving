"""Render the camera-derived 3D scene for a recorded episode without applying controls."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from avlab.carla_lab import camera_grid, save_video
from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver, semantic_metadata
from avlab.surround import CAMERA_NAMES
from avlab.world_view import overhead_view, third_person_view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--sample-period", type=float, default=0.25)
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()
    if args.every < 1 or args.fps <= 0 or args.sample_period <= 0:
        parser.error("--every, --fps and --sample-period must be positive.")
    torch.set_num_threads(1)
    driver = SemanticDriver(args.model, "cpu")
    images = np.load(args.episode / "camera.npy", mmap_mode="r", allow_pickle=False)
    navigation = np.load(args.episode / "nav.npy", mmap_mode="r", allow_pickle=False)
    if len(images) != len(navigation) or len(images) == 0:
        raise ValueError("Recording contains no synchronized RGB and speed samples.")
    args.output.mkdir(parents=True, exist_ok=False)
    frames, controls = [], []
    best_count = -1
    for index in range(0, len(images), args.every):
        rgb = images[index].copy()
        action, geometry, semantic = driver(rgb, navigation[index, 0], time_s=index * args.sample_period)
        occupancy, classes = geometry.numpy(), semantic.numpy()
        camera = camera_grid(dict(zip(CAMERA_NAMES, rgb)))
        top = np.asarray(overhead_view(occupancy, classes))
        perspective = np.asarray(third_person_view(occupancy, classes))
        panel = np.concatenate((camera, top, perspective), axis=1)
        frames.append(panel)
        counts = np.count_nonzero(classes >= 64, axis=(1, 2, 3)).tolist()
        controls.append({"recorded_frame": index, "action": action.tolist(), "semantic_voxels": counts})
        object_support = sum(counts[4:])
        if object_support > best_count:
            best_count = object_support
            Image.fromarray(panel).save(args.output / "scene.png")
    save_video(args.output / "reconstruction.mp4", frames, fps=args.fps)
    write_json(args.output / "report.json", {
        **semantic_metadata(), "recorded_episode": args.episode.name, "actions_applied": False, "results": controls,
        "sample_period_s": args.sample_period, "motion_context": driver.policy.motion_context,
        "yield_history": driver.policy.yield_history,
    })


if __name__ == "__main__":
    main()
