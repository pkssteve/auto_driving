"""Measure learned lead range and closing speed from reconstructed vehicle voxels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avlab.metrics import write_json
from avlab.semantic_labels import VEHICLE
from avlab.surround import GRID_ORIGIN, VOXEL_EDGE


FORWARD_START = 18
LATERAL_START = 12
WHEELBASE_M = 2.875


class LeadMotion(nn.Module):
    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 12, 5, padding=2), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 4)), nn.Flatten(), nn.Linear(16 * 6 * 4, 32), nn.SiLU(),
        )
        self.readout = nn.Sequential(nn.Linear(67 if temporal else 33, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, scene, signals):
        current = self.encoder(scene[:, 0:1])
        if self.temporal:
            prior = self.encoder(scene[:, 1:2])
            return self.readout(torch.cat((current, current - prior, signals), dim=1))
        return self.readout(torch.cat((current, signals[:, :1]), dim=1))


def align_previous_scene(previous, forward_displacement):
    """Express the previous vehicle voxels in the current ego position."""
    count, rows, columns = previous.shape
    lateral_positions = 2 * (torch.arange(columns, dtype=previous.dtype) + .5) / columns - 1
    forward_positions = 2 * (torch.arange(rows, dtype=previous.dtype) + .5) / rows - 1
    offset = 2 * forward_displacement / (rows * VOXEL_EDGE[0])
    lateral_grid = lateral_positions[None, None, :].expand(count, rows, columns)
    forward_grid = (forward_positions[None, :, None] + offset[:, None, None]).expand_as(lateral_grid)
    grid = torch.stack((lateral_grid, forward_grid), dim=-1)
    return F.grid_sample(previous[:, None], grid, mode="bilinear", align_corners=False)[:, 0]


def wheel_displacement(ticks, speed, steering, timestep):
    """Integrate the observed vehicle velocity and front-wheel angle up to each exposure."""
    result = [(0., 0., 0.)]
    for start, end in zip(ticks[:-1], ticks[1:], strict=True):
        distance = .5 * (speed[start:end] + speed[start + 1:end + 1]) * timestep
        step_yaw = np.tan(np.deg2rad(steering[start:end])) * distance / WHEELBASE_M
        heading = np.cumsum(step_yaw) - step_yaw / 2.
        result.append((distance @ np.cos(heading), distance @ np.sin(heading), step_yaw.sum()))
    return np.asarray(result, dtype=np.float32)


def align_wheel_motion(previous, displacement):
    """Sample the last vehicle-voxel field in the current vehicle's horizontal frame."""
    _, rows, columns = previous.shape
    x_min = GRID_ORIGIN[0] + FORWARD_START * VOXEL_EDGE[0]
    y_min = GRID_ORIGIN[1] + LATERAL_START * VOXEL_EDGE[1]
    x = x_min + (torch.arange(rows, dtype=previous.dtype)[None, :, None] + .5) * VOXEL_EDGE[0]
    y = y_min + (torch.arange(columns, dtype=previous.dtype)[None, None, :] + .5) * VOXEL_EDGE[1]
    dx, dy, yaw = torch.as_tensor(displacement, dtype=previous.dtype).T[:, :, None, None]
    cos, sin = yaw.cos(), yaw.sin()
    x_old, y_old = dx + cos * x - sin * y, dy + sin * x + cos * y
    grid = torch.stack((2 * (y_old - y_min) / (columns * VOXEL_EDGE[1]) - 1,
                        2 * (x_old - x_min) / (rows * VOXEL_EDGE[0]) - 1), dim=-1)
    return F.grid_sample(previous[:, None], grid, mode="bilinear", align_corners=False)[:, 0]


def read_recording(folder, *, lateral_range=2.2, align_ego_motion=False, align_wheels=False):
    report = json.loads((folder / "report.json").read_text())
    with np.load(folder / "reconstructed.npz", allow_pickle=False) as source:
        ticks = source["ticks"]
        file = source["source"].item()
        values = source["semantics"][:, VEHICLE, 1:7, FORWARD_START:48, LATERAL_START:36].max(axis=1)
        steering = source.get("steering_angle_deg") if align_wheels else None
    match, = (row for row in report["results"] if row["scenario"] == "lead"
              and file == f"lead-{row['controller']}-{row['seed']}-cameras.npz")
    states = [match["initial"], *match["trace"]]
    time = ticks * report["dt_s"]
    features = torch.from_numpy(values).float() / 255
    previous = torch.cat((features[:1], features[:-1]))
    dt = torch.from_numpy(np.r_[0., np.diff(time)]).float()
    speed = torch.tensor([states[i]["ego_speed_mps"] for i in ticks])
    prior_speed = torch.cat((speed[:1], speed[:-1]))
    if align_ego_motion:
        previous = align_previous_scene(previous, .5 * (speed + prior_speed) * dt)
    elif align_wheels:
        if steering is None or not np.isfinite(steering).all() or len(steering) != len(states) - 1:
            raise ValueError(f"The recording needs a measured front-wheel angle for every control tick: {folder}.")
        motion = wheel_displacement(ticks, np.asarray([row["ego_speed_mps"] for row in states]),
                                    steering, report["dt_s"])
        previous = align_wheel_motion(previous, motion)
    telemetry = torch.stack((speed / 6., (speed - prior_speed) / 6., dt / .7), dim=1)
    range_m = torch.tensor([states[i]["actor_ego_forward_m"] for i in ticks])
    closure = speed - torch.tensor([states[i]["actor_speed_mps"] for i in ticks])
    matched = (range_m > 0.) & (torch.tensor([abs(states[i]["actor_ego_lateral_m"]) for i in ticks]) <= lateral_range)
    return torch.stack((features, previous), dim=1)[matched], telemetry[matched], torch.stack((range_m, closure), dim=1)[matched]


def augment(scenes, targets, rng):
    scenes = scenes.clone()
    targets = targets.clone()
    flip = torch.rand(len(scenes), generator=rng) < .5
    scenes[flip] = scenes[flip].flip(-1)
    shifts = torch.randint(-2, 3, (len(scenes),), generator=rng)
    for offset in (-2, -1, 1, 2):
        select = shifts == offset
        block = scenes[select].roll(offset, dims=2)
        edge = slice(None, offset) if offset > 0 else slice(offset, None)
        block[:, :, edge, :] = 0
        scenes[select] = block
        targets[select, 0] += offset * VOXEL_EDGE[0]
    return scenes, targets


def shift_laterally(scenes, maximum, rng):
    shifts = torch.randint(-maximum, maximum + 1, (len(scenes),), generator=rng)
    for offset in range(-maximum, maximum + 1):
        if not offset:
            continue
        select = shifts == offset
        block = scenes[select].roll(offset, dims=3)
        edge = slice(None, offset) if offset > 0 else slice(offset, None)
        block[:, :, :, edge] = 0
        scenes[select] = block


@torch.inference_mode()
def evaluate(model, data):
    scene, signals, truth = data
    units = truth.new_tensor([12., 5.])
    estimated = model(scene, signals) * units
    errors = (estimated - truth).abs()
    return {"exposures": len(scene), "range_mae_m": float(errors[:, 0].mean()),
            "closing_speed_mae_mps": float(errors[:, 1].mean()),
            "mean_range_bias_m": float((estimated[:, 0] - truth[:, 0]).mean()),
            "prediction_rows": [[*map(float, pred), *map(float, ref)]
                                for pred, ref in zip(estimated, truth, strict=True)]}


def without_history(data):
    scene, inputs, targets = data
    scene = scene.clone()
    inputs = inputs.clone()
    scene[:, 1] = scene[:, 0]
    inputs[:, 1:] = 0.
    return scene, inputs, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train-drive", "test-drive"):
        parser.add_argument(f"--{field}", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", default=400, type=int)
    parser.add_argument("--history-dropout", default=0., type=float,
                        help="Train only the temporal model and omit its previous exposure at the given rate.")
    parser.add_argument("--lateral-range", type=float, default=2.2,
                        help="Include recordings with a lead center this far from the ego heading axis.")
    parser.add_argument("--lateral-jitter", type=int, default=0,
                        help="Shift both reconstructed scenes by this many lateral voxels during training.")
    alignment = parser.add_mutually_exclusive_group()
    alignment.add_argument("--align-ego-motion", action="store_true",
                           help="Translate the prior vehicle voxels with longitudinal motion.")
    alignment.add_argument("--align-wheel-motion", action="store_true",
                           help="Translate and rotate prior voxels using speed and the front-wheel angle.")
    parser.add_argument("--balance-drives", action="store_true",
                        help="Give each training drive equal sampling weight regardless of its exposure count.")
    args = parser.parse_args()
    paths = (*args.train_drive, *args.test_drive)
    if args.steps < 80 or len({name.resolve() for name in paths}) != len(paths):
        parser.error("Use separate training and test drives and at least 80 steps.")
    if not 0. <= args.history_dropout < 1.:
        parser.error("History dropout must be nonnegative and less than one.")
    if not 0. < args.lateral_range <= 9.:
        parser.error("Use a lead lateral range between zero and nine meters.")
    if not 0 <= args.lateral_jitter <= 4:
        parser.error("Use at most four lateral voxels of shift.")
    torch.set_num_threads(1)
    observations = {"lateral_range": args.lateral_range, "align_ego_motion": args.align_ego_motion,
                    "align_wheels": args.align_wheel_motion}
    fit = [read_recording(path, **observations) for path in args.train_drive]
    tests = {str(path): read_recording(path, **observations) for path in args.test_drive}
    if any(not len(data[0]) for data in (*fit, *tests.values())):
        parser.error("Every sequence must show the lead actor ahead of the ego vehicle.")
    training = tuple(torch.cat(column) for column in zip(*fit, strict=True))
    exposure_weights = (torch.cat([torch.full((len(data[0]),), 1 / len(data[0])) for data in fit])
                        if args.balance_drives else None)
    units = training[-1].new_tensor([12., 5.])
    args.output.mkdir(parents=True, exist_ok=False)
    results = {"training_exposures": len(training[0]), "training_drives": [str(path) for path in args.train_drive],
               "selected_by_training_steps_only": args.steps, "variants": {}, "with_history_missing": {},
               "history_dropout": args.history_dropout, "lateral_range_m": args.lateral_range,
               "lateral_jitter_voxels": args.lateral_jitter, "align_ego_motion": args.align_ego_motion,
               "align_wheel_motion": args.align_wheel_motion,
               "balance_drives": args.balance_drives}
    for temporal in ((True,) if args.history_dropout else (False, True)):
        torch.manual_seed(80290)
        rng = torch.Generator().manual_seed(80293)
        history_rng = torch.Generator().manual_seed(80492)
        lateral_rng = torch.Generator().manual_seed(80494)
        model = LeadMotion(temporal)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.004)
        for _ in range(args.steps):
            index = (torch.randint(len(training[0]), (64,), generator=rng) if exposure_weights is None else
                     torch.multinomial(exposure_weights, 64, replacement=True, generator=rng))
            observations, signals, goals = (tensor[index] for tensor in training)
            observations, goals = augment(observations, goals, rng)
            if args.lateral_jitter:
                shift_laterally(observations, args.lateral_jitter, lateral_rng)
            if args.history_dropout:
                omit = torch.rand(len(observations), generator=history_rng) < args.history_dropout
                observations[omit, 1] = observations[omit, 0]
                signals[omit, 1:] = 0.
            expected = goals / units
            predicted = model(observations, signals)
            loss = F.smooth_l1_loss(predicted, expected, beta=.12)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        name = "temporal" if temporal else "single"
        results["variants"][name] = {key: evaluate(model, value) for key, value in tests.items()}
        if temporal:
            results["with_history_missing"][name] = {key: evaluate(model, without_history(value))
                                                       for key, value in tests.items()}
        torch.save({"architecture": "lead-motion-prototype-v1", "temporal": temporal,
                    "align_ego_motion": args.align_ego_motion and temporal,
                    "align_wheel_motion": args.align_wheel_motion and temporal,
                    "weights": model.state_dict()}, args.output / f"{name}.pt")
        write_json(args.output / "training.json", results)
    print({key: {case: {metric: row[metric] for metric in ("range_mae_m", "closing_speed_mae_mps")}
                 for case, row in rows.items()} for key, rows in results["variants"].items()}, flush=True)


if __name__ == "__main__":
    main()
