from bisect import bisect_right
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from avlab.metrics import write_json


class CameraPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=3), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(),
            nn.Linear(480, 64), nn.ReLU(),
        )
        self.planner = nn.Sequential(nn.Linear(67, 64), nn.ReLU(), nn.Linear(64, 2), nn.Tanh())

    def encode(self, camera):
        return self.encoder(camera.permute(0, 3, 1, 2).float() / 255.0)

    def forward(self, camera, nav):
        return self.planner(torch.cat((self.encode(camera), nav), dim=1))


class ImitationDataset(Dataset):
    def __init__(self, directories, files=("camera", "nav", "action")):
        self.episodes = []
        self.ends = []
        size = 0
        for directory in directories:
            arrays = tuple(np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in files)
            frames = len(arrays[0])
            if frames == 0 or any(len(array) != frames for array in arrays):
                raise ValueError(f"Invalid episode length in {directory}")
            self.episodes.append(arrays)
            size += frames
            self.ends.append(size)
        if not size:
            raise ValueError("No collected camera episodes were found.")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        source = bisect_right(self.ends, index)
        frame = index - (self.ends[source - 1] if source else 0)
        return tuple(torch.from_numpy(array[frame].copy()) for array in self.episodes[source])


def fit_camera(args):
    torch.manual_seed(args.seed)
    train = {path.name: path for path in args.train.glob("seed-*") if path.is_dir()}
    val = {path.name: path for path in args.validation.glob("seed-*") if path.is_dir()}
    if train.keys() & val.keys():
        raise ValueError("Training and validation must have different episode seeds.")
    train_loader = DataLoader(ImitationDataset(sorted(train.values())), batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(ImitationDataset(sorted(val.values())), batch_size=args.batch)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    model = CameraPolicy().to(device)
    optimize = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss = nn.SmoothL1Loss()
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        errors = []
        for training, loader in ((True, train_loader), (False, val_loader)):
            model.train(training)
            running_loss = 0.0
            with torch.set_grad_enabled(training):
                for camera, nav, expected in loader:
                    error = loss(model(camera.to(device), nav.to(device)), expected.to(device))
                    if training:
                        optimize.zero_grad(set_to_none=True)
                        error.backward()
                        optimize.step()
                    running_loss += error.item() * len(camera)
            errors.append(running_loss / len(loader.dataset))
        row = {"epoch": epoch, "train_loss": errors[0], "validation_loss": errors[1]}
        history.append(row)
        write_json(args.output / "training.json", history)
        if errors[1] < best:
            best = errors[1]
            temporary = args.output / "camera.pt.tmp"
            torch.save({"format": 1, "model": model.state_dict()}, temporary)
            temporary.replace(args.output / "camera.pt")
        print(row, flush=True)


def load_camera(path, device="cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload["format"] != 1:
        raise ValueError("Unsupported camera checkpoint format.")
    model = CameraPolicy().to(device)
    model.load_state_dict(payload["model"])
    return model.eval()


@torch.inference_mode()
def camera_features(model, obs):
    device = next(model.parameters()).device
    camera = torch.from_numpy(obs["camera"]).unsqueeze(0).to(device)
    nav = torch.from_numpy(obs["nav"]).unsqueeze(0).to(device)
    features = torch.cat((model.encode(camera), nav), dim=1)
    action = model.planner(features)
    return torch.cat((features, action), dim=1).squeeze(0).cpu().numpy()


class ResidualPolicyEnv(gym.Wrapper):
    def __init__(self, env, model):
        super().__init__(env)
        self.model = model
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (69,), dtype=np.float32)

    def _observation(self, obs):
        start = perf_counter()
        features = camera_features(self.model, obs)
        self.encoder_latency_ms = (perf_counter() - start) * 1000
        self.base_action = features[-2:]
        return features

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._observation(obs), info

    def step(self, action):
        adjustment = np.asarray(action) * np.array([0.25, 0.35], dtype=np.float32)
        obs, reward, terminated, truncated, info = self.env.step(np.clip(self.base_action + adjustment, -1, 1))
        return self._observation(obs), reward, terminated, truncated, info
