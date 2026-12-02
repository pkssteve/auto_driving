"""Train lane recovery on camera road planes with CARLA lookahead supervision."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avlab.lane_steering import FORWARD, LANE_STEERING, LATERAL, LOOKAHEAD_M, LaneAngleModel, LaneProjection
from avlab.metrics import write_json
from avlab.route_control import ROUTE_ANGLE_SCALE
from avlab.semantic_world import SemanticDriver
from avlab.surround import _episode_directories, _save_checkpoint


def load_episodes(folder, projection):
    for episode in _episode_directories(folder):
        rgb = np.load(episode / "camera.npy", allow_pickle=False, mmap_mode="r")
        nav = np.load(episode / "nav.npy", allow_pickle=False)
        if len(rgb) != len(nav) or not len(rgb):
            raise ValueError(f"Camera and route labels must be paired: {episode}")
        ground = torch.from_numpy(np.stack([projection(frame) for frame in rgb]))
        yield episode.name, ground, torch.from_numpy(nav[:, 1].copy()) * ROUTE_ANGLE_SCALE


def perturb(ground, angles, offset, heading):
    """Move the ego origin laterally, then rotate its frame on the road surface."""
    forward, lateral = torch.meshgrid(torch.from_numpy(FORWARD), torch.from_numpy(LATERAL), indexing="ij")
    cos, sin = heading.cos()[:, None, None], heading.sin()[:, None, None]
    source_x = cos * forward - sin * lateral
    source_y = sin * forward + cos * lateral + offset[:, None, None]
    grid = torch.stack((2 * (source_y - LATERAL[0]) / (LATERAL[-1] - LATERAL[0]) - 1,
                        2 * (source_x - FORWARD[0]) / (FORWARD[-1] - FORWARD[0]) - 1), dim=-1)
    moved = F.grid_sample(ground, grid, align_corners=True)
    # Re-express the teacher's forward target in the perturbed ego frame.
    target_y = LOOKAHEAD_M * angles.tan() - offset
    return moved, torch.atan2(target_y, torch.full_like(target_y, LOOKAHEAD_M)) - heading


def validation_poses(episodes):
    for name, ground, angles in episodes:
        for offset, heading in ((0, 0), (.65, .04), (-.65, -.04), (.65, -.04), (-.65, .04),
                                (1.0, .09), (-1.0, -.09), (0, .11), (0, -.11)):
            moved, target = perturb(ground, angles, torch.full_like(angles, offset), torch.full_like(angles, heading))
            yield name, "centered" if offset == heading == 0 else "recovery", moved, target


@torch.no_grad()
def measure(model, poses):
    totals = {name: {"absolute_error": 0.0, "count": 0, "correct_direction": 0, "direction_count": 0}
              for name in ("centered", "recovery")}
    for _, category, ground, target in poses:
        result = torch.cat([model(batch) for batch in ground.split(48)])
        direction = target.abs() > .035
        row = totals[category]
        row["absolute_error"] += float((target - result).abs().sum())
        row["count"] += len(target)
        row["direction_count"] += int(direction.sum())
        row["correct_direction"] += int((direction & (target.sign() == result.sign())).sum())
    for row in totals.values():
        row["angle_mae_rad"] = row.pop("absolute_error") / row["count"]
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "train", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=36)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    torch.set_num_threads(1)
    torch.manual_seed(4918)
    projection = LaneProjection()
    train = list(load_episodes(args.train, projection))
    validation = list(load_episodes(args.validation, projection))
    if not train or not validation or {row[0] for row in train} & {row[0] for row in validation}:
        raise ValueError("Use disjoint, nonempty camera recording sets for training and validation.")
    images, labels = (torch.cat(values) for values in zip(*(row[1:] for row in train), strict=True))
    poses = list(validation_poses(validation))
    model = LaneAngleModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    # Check that the source checkpoint can drive before composing a candidate.
    SemanticDriver(args.checkpoint, "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    payload["lane_steering"] = LANE_STEERING
    args.output.mkdir(parents=True, exist_ok=True)
    history = {"training_episodes": [row[0] for row in train],
               "validation_episodes": [row[0] for row in validation], "epochs": []}
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for batch in torch.randperm(len(images)).split(40):
            ground, angles = images[batch], labels[batch]
            keep = torch.rand(len(batch)) < 0.2
            offset = (torch.rand_like(angles) * 2 - 1) * 1.25 * ~keep
            heading = (torch.rand_like(angles) * 2 - 1) * 0.13 * ~keep
            ground, target = perturb(ground, angles, offset, heading)
            mirror = torch.rand(len(batch)) < 0.5
            ground[mirror] = ground[mirror].flip(-1)
            target[mirror] *= -1
            ground = ground * (0.80 + 0.40 * torch.rand((len(batch), 4, 1, 1)))
            loss = F.smooth_l1_loss(model(ground), target, beta=0.035)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            stats = measure(model, poses)
            history["epochs"].append({"epoch": epoch, **stats})
            score = stats["recovery"]["angle_mae_rad"] + stats["centered"]["angle_mae_rad"]
            if score < best:
                best = score
                history["selected_epoch"] = epoch
                payload["lane_angle"] = model.state_dict()
                _save_checkpoint(payload, args.output / "camera-lane-pedals.pt")
            write_json(args.output / "training.json", history)
            print(epoch, stats, flush=True)


if __name__ == "__main__":
    main()
