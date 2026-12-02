"""Camera-based estimate of clearance above the teacher's braking buffer."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from avlab.camera_rig import MODEL_Y_2025, policy_camera_names
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.vision import ImitationDataset


FRONT_CAMERAS = policy_camera_names(MODEL_Y_2025)[:3]
MAX_CLEARANCE_M = MAX_SPEED**2 / 2
BRAKING_MARGIN_M = 2.0
CAMERA_INTERVAL_SECONDS = 0.25
HAZARD_SCENARIOS = {"lead", "obstacle", "pedestrian"}


class CameraClearance(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(3 * 24 * 3 * 5, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, camera):
        batch = len(camera)
        views = camera[:, :len(FRONT_CAMERAS), 34:82, 26:134].flatten(0, 1)
        features = self.encoder(views.permute(0, 3, 1, 2).float() / 255)
        return self.head(features.reshape(batch, -1)).squeeze(-1).sigmoid() * MAX_CLEARANCE_M


def clearance_speed_limit(clearance, near_margin_m=BRAKING_MARGIN_M):
    near = ((12 - clearance) / 4).clamp(0, 1)
    margin = BRAKING_MARGIN_M + near * (near_margin_m - BRAKING_MARGIN_M)
    return (2 * (clearance - margin).clamp_min(0)).sqrt().clamp_max(MAX_SPEED)


class HazardGuard:
    def __init__(self, path, device):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["format"] != 1 or tuple(payload["front_cameras"]) != FRONT_CAMERAS:
            raise ValueError("Hazard checkpoint does not match the front camera configuration.")
        self.model = CameraClearance().to(device).eval()
        self.model.load_state_dict(payload["camera_clearance"])
        self.near_margin_m = payload.get("near_margin_m", BRAKING_MARGIN_M)

    def limit_action(self, camera, action):
        speed_limit = 2 * clearance_speed_limit(self.model(camera), self.near_margin_m) / MAX_SPEED - 1
        return torch.stack((action[:, 0], torch.minimum(action[:, 1], speed_limit)), dim=1)


def recorded_clearance(action, scenario):
    if scenario not in HAZARD_SCENARIOS:
        return torch.full_like(action[:, 1], MAX_CLEARANCE_M)
    speed = (1 + action[:, 1]) * MAX_SPEED / 2
    return speed.square() / 2


def _episodes(path):
    return sorted(p for p in path.rglob("seed-*") if p.is_dir())


def _training_data(episodes):
    cameras, labels = [], []
    for episode in episodes:
        batches = DataLoader(ImitationDataset([episode], ("camera", "action")), batch_size=32)
        for camera, action in batches:
            cameras.append(camera[:, :len(FRONT_CAMERAS)].contiguous())
            labels.append(recorded_clearance(action, episode.parent.name))
    if not cameras:
        raise ValueError("No recorded episodes were found.")
    return TensorDataset(torch.cat(cameras), torch.cat(labels))


def _epoch(model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for rgb, expected in batches:
            predicted = model(rgb)
            weight = torch.where(expected < 8.0, 3.0, 1.0)
            error = F.smooth_l1_loss(predicted / MAX_CLEARANCE_M, expected / MAX_CLEARANCE_M, reduction="none")
            loss = (weight * error).mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(rgb)
    return total / len(batches.dataset)


@torch.inference_mode()
def fit_near_margin(model, training):
    errors = []
    for rgb, expected in training:
        estimated = model(rgb)
        in_range = (expected <= 4.5) & (estimated <= 10)
        errors.append((estimated - expected)[in_range])
    residuals = torch.cat(errors)
    if not len(residuals):
        return BRAKING_MARGIN_M, 0
    upper_residual = residuals.quantile(0.9).item()
    return max(BRAKING_MARGIN_M, upper_residual + MAX_SPEED * CAMERA_INTERVAL_SECONDS), len(residuals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--validation", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=36)
    cli.add_argument("--seed", type=int, default=112)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("--epochs must be positive.")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    train, validation = _episodes(args.train), _episodes(args.validation)
    if {p.name for p in train} & {p.name for p in validation}:
        raise ValueError("Training and validation need different episode seeds.")
    batches = DataLoader(_training_data(train), batch_size=24, shuffle=True)
    checks = DataLoader(_training_data(validation), batch_size=24)
    model = CameraClearance()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = _epoch(model, batches, optimizer)
        validation_loss = _epoch(model, checks)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
        if validation_loss < best:
            best = validation_loss
            temporary = args.output / "hazard.pt.tmp"
            torch.save({"format": 1, "front_cameras": FRONT_CAMERAS,
                        "camera_clearance": model.state_dict()}, temporary)
            temporary.replace(args.output / "hazard.pt")
        print(history[-1], flush=True)
    write_json(args.output / "training.json", {
        "train_episodes": [str(p.relative_to(args.train)) for p in train],
        "validation_episodes": [str(p.relative_to(args.validation)) for p in validation],
        "training_frames": len(batches.dataset), "validation_frames": len(checks.dataset),
        "seed": args.seed, "braking_margin_m": BRAKING_MARGIN_M, "epochs": history,
    })
    payload = torch.load(args.output / "hazard.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(payload["camera_clearance"])
    model.eval()
    near_margin_m, samples = fit_near_margin(model, DataLoader(batches.dataset, batch_size=24))
    temporary = args.output / "hazard-calibrated.pt.tmp"
    torch.save({**payload, "near_margin_m": near_margin_m}, temporary)
    temporary.replace(args.output / "hazard-calibrated.pt")
    write_json(args.output / "calibration.json", {"near_margin_m": near_margin_m, "training_frames": samples})


if __name__ == "__main__":
    main()
