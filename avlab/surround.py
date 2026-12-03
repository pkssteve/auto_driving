from collections import Counter
from dataclasses import asdict
from math import cos, log, radians, sin, tan

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from avlab.camera_rig import CAMERA_RIGS, DEPTH_STRIDE, IMAGE_SHAPE, MAX_DEPTH_METERS, MODEL_Y_2025
from avlab.metrics import write_json
from avlab.hazard import HazardGuard
from avlab.route_control import MAX_SPEED, STOP_BRAKING_GAIN, STOP_GAP_SCALE, STOP_MARGIN_M, navigation_steering
from avlab.vision import ImitationDataset


# Voxel indices are ordered Z, X, Y. Positions and edge lengths are in meters.
GRID_SHAPE = (10, 72, 48)
GRID_ORIGIN = (-12.0, -18.0, -1.0)
VOXEL_EDGE = (0.75, 0.75, 0.5)
MOUNTS = tuple(mount for mount in CAMERA_RIGS[MODEL_Y_2025] if mount.exterior)
CAMERA_NAMES = tuple(mount.name for mount in MOUNTS)
NEAR_DISTANCE_M = 15.0


def vehicle_rays(stride=DEPTH_STRIDE, *, image_shape=IMAGE_SHAPE):
    height, width, _ = image_shape
    v, u = torch.meshgrid(torch.arange(0, height, stride), torch.arange(0, width, stride), indexing="ij")
    directions = []
    for mount in MOUNTS:
        pitch, yaw = radians(mount.pitch), radians(mount.yaw)
        focal = width / (2 * tan(radians(mount.fov) / 2))
        right, up = (u + 0.5 - width / 2) / focal, (height / 2 - v - 0.5) / focal
        forward_axis = torch.tensor((cos(pitch) * cos(yaw), cos(pitch) * sin(yaw), sin(pitch)))
        right_axis = torch.tensor((-sin(yaw), cos(yaw), 0.0))
        up_axis = torch.tensor((-sin(pitch) * cos(yaw), -sin(pitch) * sin(yaw), cos(pitch)))
        directions.append(forward_axis + right[..., None] * right_axis + up[..., None] * up_axis)
    origins = torch.tensor([(mount.x, mount.y, mount.z) for mount in MOUNTS])[:, None, None, :]
    return origins, torch.stack(directions)


class RGBWorld(nn.Module):
    def __init__(self):
        super().__init__()
        origins, rays = vehicle_rays()
        self.register_buffer("origins", origins, persistent=False)
        self.register_buffer("rays", rays, persistent=False)
        self.register_buffer("grid_origin", torch.tensor(GRID_ORIGIN), persistent=False)
        self.register_buffer("voxel_edge", torch.tensor(VOXEL_EDGE), persistent=False)
        ground = origins[..., 2] / (-rays[..., 2]).clamp_min(0.01)
        self.register_buffer("ground_log", ground.clamp(0.25, MAX_DEPTH_METERS).log(), persistent=False)
        self.local = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(16, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
        )
        self.correction = nn.Conv2d(32, 1, 3, padding=1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def log_depth(self, rgb):
        batch, cameras = rgb.shape[:2]
        views = rgb[:, :, ::DEPTH_STRIDE, ::DEPTH_STRIDE].flatten(0, 1)
        prior = self.ground_log.expand(batch, -1, -1, -1).flatten(0, 1).unsqueeze(1)
        local = self.local(torch.cat((views.permute(0, 3, 1, 2).float() / 255, prior / log(MAX_DEPTH_METERS)), dim=1))
        context = F.interpolate(self.context(local), size=local.shape[-2:], mode="bilinear", align_corners=False)
        depth = prior + self.correction(torch.cat((local, context), dim=1))
        return depth.clamp(log(0.25), log(MAX_DEPTH_METERS)).reshape(batch, cameras, *views.shape[1:3])

    def voxel_indices(self, positions, valid):
        z_size, x_size, y_size = GRID_SHAPE
        x, y, z = ((positions - self.grid_origin) / self.voxel_edge).floor().long().unbind(-1)
        valid = valid & (x >= 0) & (x < x_size) & (y >= 0) & (y < y_size) & (z >= 0) & (z < z_size)
        local_x, local_y, local_z = positions.unbind(-1)
        ego = (local_x.abs() < 2.45) & (local_y.abs() < 1.03) & (local_z > -0.1) & (local_z < 1.55)
        valid = valid & ~ego
        indices = ((z * x_size + x) * y_size + y).masked_fill(~valid, 0).flatten(1)
        return indices, valid.flatten(1)

    def _evidence(self, positions, valid):
        indices, in_grid = self.voxel_indices(positions, valid)
        values = in_grid.to(torch.int32)
        grid = values.new_zeros((len(values), GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]))
        return grid.scatter_add_(1, indices, values).view(-1, *GRID_SHAPE) > 0

    def reconstruct(self, depth):
        travel = self.rays * depth.unsqueeze(-1)
        valid_depth = depth >= 0.25
        occupied = self._evidence(self.origins + travel, valid_depth & (depth < MAX_DEPTH_METERS - 0.1))
        free = self._evidence(self.origins + travel / 3, valid_depth)
        free |= self._evidence(self.origins + travel * (2 / 3), valid_depth)
        # +1 observed surface, -1 sampled free space, 0 unknown.
        return occupied.to(torch.int8) - (free & ~occupied).to(torch.int8)

    def forward(self, rgb):
        return self.reconstruct(self.log_depth(rgb).exp())


class BirdseyePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(GRID_SHAPE[0], 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(32 * 6 * 4 + 3, 96), nn.SiLU(), nn.Linear(96, 2), nn.Tanh())

    def forward(self, volume, nav):
        return self.head(torch.cat((self.encoder(volume.float()), nav), dim=1))


def world_metadata():
    return {
        "format": 1, "camera_rig": MODEL_Y_2025, "camera_names": CAMERA_NAMES,
        "mounts": [asdict(mount) for mount in MOUNTS],
        "grid_shape_zxy": GRID_SHAPE, "grid_origin_xyz_m": GRID_ORIGIN, "voxel_edge_xyz_m": VOXEL_EDGE,
        "max_depth_m": MAX_DEPTH_METERS, "evidence": {"-1": "sampled_free", "0": "unknown", "1": "surface"},
    }


class WorldDriver:
    def __init__(self, path, device, hazard_model=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["world_metadata"] != world_metadata():
            raise ValueError("World checkpoint calibration or voxel grid does not match this runtime.")
        self.device = torch.device(device)
        self.world = RGBWorld().to(self.device).eval()
        self.policy = BirdseyePolicy().to(self.device).eval()
        self.world.load_state_dict(payload["depth"])
        self.policy.load_state_dict(payload["policy"])
        self.mapped_stop_envelope = payload.get("mapped_stop_envelope", False)
        self.hazard = HazardGuard(hazard_model, self.device) if hazard_model is not None else None

    def actions(self, volume, nav):
        action = self.policy(volume, nav)
        if self.mapped_stop_envelope:
            gap = nav[:, 2] * STOP_GAP_SCALE
            limit_mps = (STOP_BRAKING_GAIN * (gap - STOP_MARGIN_M).clamp_min(0)).sqrt().clamp_max(MAX_SPEED)
            limit = 2 * limit_mps / MAX_SPEED - 1
            action = torch.stack((action[:, 0], torch.minimum(action[:, 1], limit)), dim=1)
        return action

    @torch.inference_mode()
    def __call__(self, obs):
        camera = torch.from_numpy(obs["camera"]).unsqueeze(0).to(self.device)
        volume = self.world(camera)
        nav = torch.from_numpy(obs["nav"]).unsqueeze(0).to(self.device)
        action = self.actions(volume, nav)
        if self.hazard is not None:
            action = self.hazard.limit_action(camera, action)
        return action[0].cpu().numpy(), volume[0]


def _episode_directories(root):
    directories = sorted(path for path in root.rglob("seed-*") if path.is_dir())
    if len({path.name for path in directories}) != len(directories):
        raise ValueError(f"Duplicate episode seed under {root}")
    return directories


def _diagnostic_metrics(totals):
    frames = totals["frames"]
    result = {"frames": frames, "depth_relative_error": totals["depth_error"] / totals["depth_pixels"]}
    for name, count in (("near_depth_relative_error", "near_pixels"), ("occupied_voxel_iou", "occupied_union")):
        result[name] = totals[name] / totals[count] if totals[count] else None
    for mode in ("rgb_policy", "reference_depth_policy", "route_steering"):
        result[mode] = {
            "steering_mae": totals[f"{mode}_steering"] / frames,
            "target_speed_mae_mps": totals[f"{mode}_speed"] * MAX_SPEED / (2 * frames),
            "missed_braking_frames": totals[f"{mode}_missed_braking"],
            "approach_overspeed_frames": totals[f"{mode}_approach_overspeed"],
            "unnecessary_braking_frames": totals[f"{mode}_unnecessary_braking"],
        }
    result["braking_frames"] = totals["braking_frames"]
    result["slow_approach_frames"] = totals["slow_approach_frames"]
    result["cruise_frames"] = totals["cruise_frames"]
    return result


@torch.inference_mode()
def diagnose_world(args):
    driver = WorldDriver(args.world_model, args.device)
    totals = Counter()
    rows = []
    for episode in _episode_directories(args.dataset):
        data = ImitationDataset([episode], ("camera", "depth_cm", "nav", "action"))
        stats = Counter()
        for rgb, depth_cm, nav, action in DataLoader(data, batch_size=args.batch):
            nav = nav.to(driver.device)
            action = action.to(driver.device)
            reference_depth = (depth_cm.to(device=driver.device, dtype=torch.float32) / 100).clamp(0.25, MAX_DEPTH_METERS)
            estimated_depth = driver.world.log_depth(rgb.to(driver.device)).exp()
            relative_error = (estimated_depth - reference_depth).abs() / reference_depth
            near = reference_depth < NEAR_DISTANCE_M
            estimated = driver.world.reconstruct(estimated_depth)
            reference = driver.world.reconstruct(reference_depth)
            occupied, reference_occupied = estimated == 1, reference == 1

            rgb_action = driver.actions(estimated, nav)
            reference_action = driver.actions(reference, nav)
            routed_action = rgb_action.clone()
            routed_action[:, 0] = torch.as_tensor(navigation_steering(nav.cpu().numpy()), device=driver.device)
            target_mps = (action[:, 1] + 1) * MAX_SPEED / 2
            braking = target_mps <= 1.0
            slow_approach = target_mps <= 3.0
            cruise = target_mps >= 4.5
            stats.update({
                "frames": len(rgb), "depth_error": relative_error.sum().item(), "depth_pixels": relative_error.numel(),
                "near_depth_relative_error": relative_error[near].sum().item(), "near_pixels": near.sum().item(),
                "occupied_voxel_iou": (occupied & reference_occupied).sum().item(),
                "occupied_union": (occupied | reference_occupied).sum().item(),
                "braking_frames": braking.sum().item(), "cruise_frames": cruise.sum().item(),
                "slow_approach_frames": slow_approach.sum().item(),
            })
            for name, prediction in (("rgb_policy", rgb_action), ("reference_depth_policy", reference_action),
                                     ("route_steering", routed_action)):
                steer, speed = (prediction - action).abs().sum(dim=0).tolist()
                speed_mps = (prediction[:, 1] + 1) * MAX_SPEED / 2
                stats.update({f"{name}_steering": steer, f"{name}_speed": speed,
                              f"{name}_missed_braking": (braking & (speed_mps > 2)).sum().item(),
                              f"{name}_approach_overspeed": (slow_approach & (speed_mps > target_mps + 1)).sum().item(),
                              f"{name}_unnecessary_braking": (cruise & (speed_mps <= 2)).sum().item()})
        totals.update(stats)
        rows.append({"episode": str(episode.relative_to(args.dataset)), **_diagnostic_metrics(stats)})
    if not rows:
        raise ValueError(f"No recorded episodes under {args.dataset}")
    write_json(args.output, {
        "world_model": str(args.world_model), "near_distance_m": NEAR_DISTANCE_M,
        "reference_depth_range_m": [0.25, MAX_DEPTH_METERS],
        "braking_thresholds_mps": {"teacher_braking": 1.0, "teacher_cruise": 4.5, "predicted_braking": 2.0},
        "approach_thresholds_mps": {"teacher_slow_approach": 3.0, "allowed_overspeed": 1.0},
        "summary": _diagnostic_metrics(totals), "episodes": rows,
    })


def _depth_epoch(world, loader, device, optimizer=None, *, near_braking=False):
    world.train(optimizer is not None)
    total_loss, total_error, pixels = 0.0, 0.0, 0
    near_error, near_pixels = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for rgb, depth_cm, _, _ in loader:
            expected = depth_cm.to(device=device, dtype=torch.float32) / 100
            expected = expected.clamp(0.25, MAX_DEPTH_METERS)
            log_depth = world.log_depth(rgb.to(device))
            loss = F.smooth_l1_loss(log_depth, expected.log(), reduction="none")
            near = expected < NEAR_DISTANCE_M
            relative_delta = (log_depth.exp() - expected) / expected
            if near_braking:
                # Give close surfaces more weight while retaining far-depth supervision.
                relative_loss = F.smooth_l1_loss(relative_delta, torch.zeros_like(relative_delta), reduction="none")
                loss = (loss * torch.where(near, 3.0, 1.0) + 0.5 * relative_loss * near).mean()
            else:
                loss = (loss * torch.where(expected < 25, 2.0, 1.0)).mean()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                error = relative_delta.abs().sum().item()
                near_error += relative_delta.abs().masked_select(near).sum().item()
                near_pixels += near.sum().item()
            pixels += expected.numel()
            total_loss += loss.item() * expected.numel()
            total_error += error
    return {"loss": total_loss / pixels, "mean_absolute_relative_error": total_error / pixels,
            "near_mean_absolute_relative_error": near_error / near_pixels if near_pixels else None}


@torch.no_grad()
def _reconstructed_dataset(world, loader, device):
    volumes, navigation, actions = [], [], []
    world.eval()
    for rgb, _, nav, action in loader:
        volumes.append(world(rgb.to(device)).cpu())
        navigation.append(nav)
        actions.append(action)
    return TensorDataset(torch.cat(volumes), torch.cat(navigation), torch.cat(actions))


def _policy_epoch(policy, loader, device, optimizer=None, *, near_braking=False):
    policy.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for volume, nav, action in loader:
            target = action.to(device)
            prediction = policy(volume.to(device), nav.to(device))
            error = F.smooth_l1_loss(prediction, target, reduction="none")
            if near_braking:
                low_speed = target[:, 1] <= 2 * 2.0 / MAX_SPEED - 1
                overspeed = low_speed & (prediction[:, 1] > target[:, 1])
                loss = (error[:, 1] * (1.0 + 2.0 * low_speed + 2.0 * overspeed)).mean()
            else:
                loss = ((error[:, 0] + error[:, 1] * torch.where(target[:, 1] < 0.7, 3.0, 1.0)) / 2).mean()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(volume)
    return total / len(loader.dataset)


def _save_checkpoint(value, path):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train_world(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    training = _episode_directories(args.train)
    validation = _episode_directories(args.validation)
    if {path.name for path in training} & {path.name for path in validation}:
        raise ValueError("Training and validation must have different episode seeds.")
    fields = ("camera", "depth_cm", "nav", "action")
    train = ImitationDataset(training, fields)
    val = ImitationDataset(validation, fields)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = world_metadata()
    braking_source = getattr(args, "initialize_braking_from", None)
    near_braking = braking_source is not None
    write_json(args.output / "world-config.json", {
        **metadata, "seed": args.seed, "train_episodes": len(training), "train_frames": len(train),
        "validation_episodes": len(validation), "validation_frames": len(val),
        "initialize_braking_from": str(braking_source) if near_braking else None,
    })
    train_depth = DataLoader(train, batch_size=args.batch, shuffle=True)
    val_depth = DataLoader(val, batch_size=args.batch)
    initialized = WorldDriver(braking_source, device) if near_braking else None
    world = initialized.world if initialized else RGBWorld().to(device)
    optimizer = torch.optim.AdamW(world.parameters(), lr=4e-4 if near_braking else 7e-4)
    initial_key = "initial_checkpoint_validation" if near_braking else "ground_prior_validation"
    history = {initial_key: _depth_epoch(world, val_depth, device, near_braking=near_braking), "depth": [], "policy": []}
    best = float("inf")
    depth_path = args.output / "depth.pt"
    for epoch in range(1, args.depth_epochs + 1):
        row = {"epoch": epoch, "train": _depth_epoch(world, train_depth, device, optimizer, near_braking=near_braking),
               "validation": _depth_epoch(world, val_depth, device, near_braking=near_braking)}
        history["depth"].append(row)
        if row["validation"]["loss"] < best:
            best = row["validation"]["loss"]
            _save_checkpoint(world.state_dict(), depth_path)
        write_json(args.output / "training.json", history)
        print("depth", row, flush=True)
    world.load_state_dict(torch.load(depth_path, map_location=device, weights_only=True))
    train_volume = _reconstructed_dataset(world, train_depth, device)
    val_volume = _reconstructed_dataset(world, val_depth, device)
    train_policy = DataLoader(train_volume, batch_size=32, shuffle=True)
    val_policy = DataLoader(val_volume, batch_size=32)
    policy = initialized.policy if initialized else BirdseyePolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=6e-4)
    best = float("inf")
    for epoch in range(1, args.policy_epochs + 1):
        row = {"epoch": epoch, "train_loss": _policy_epoch(policy, train_policy, device, optimizer, near_braking=near_braking),
               "validation_loss": _policy_epoch(policy, val_policy, device, near_braking=near_braking)}
        history["policy"].append(row)
        if row["validation_loss"] < best:
            best = row["validation_loss"]
            _save_checkpoint({"world_metadata": metadata, "depth": world.state_dict(), "policy": policy.state_dict(),
                              "mapped_stop_envelope": near_braking},
                             args.output / "world-policy.pt")
        write_json(args.output / "training.json", history)
        print("birdseye policy", row, flush=True)
