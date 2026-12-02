"""Learn a lane encoder and train its steering head on camera-free lane observations."""

import argparse
from functools import partial
from pathlib import Path
import runpy

import numpy as np
from stable_baselines3 import PPO
import torch
from torch import nn
from torch.nn import functional as F

from avlab.lane_steering import LANE_CONTROL_HIDDEN, LANE_CONTROL_INPUTS, LANE_POSE_CONTEXT, LANE_POSE_SCALE
from avlab.longitudinal import REGEN_DECEL_MPS2
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_world import STEERING_ANGLE_SCALE_DEG, SemanticDriver
from avlab.surround import VOXEL_EDGE
from avlab.voxel_lane import FORWARD, LATERAL, VOXEL_LANE_CONTEXT, VoxelLaneEncoder


X = torch.tensor(FORWARD).reshape(1, -1, 1)
Y = torch.tensor(LATERAL).reshape(1, 1, -1)
SCALE = torch.tensor(LANE_POSE_SCALE)
MODES = ("clear", "faded", "centerline")
TOPOLOGY_MODES = (*MODES, "divided-faded", "divided-no-paint")


def depict(rng, lateral, heading, curvature, width, left, right, mode):
    """Render ground-level evidence for the training simulator only."""
    parameter = lambda values: torch.as_tensor(values, dtype=torch.float32).reshape(-1, 1, 1)
    lateral, heading, curvature, width, left, right, mode = map(
        parameter, (lateral, heading, curvature, width, left, right, mode))
    count = len(lateral)
    slope = heading.tan()
    position = lateral + slope * X + .5 * curvature * X.square()
    offset = (Y - position) / width
    edge_left, edge_right = -.5 - left, .5 + right
    inside = ((offset - edge_left) * (width / .5) + .5).clamp(0, 1)
    inside *= ((edge_right - offset) * (width / .5) + .5).clamp(0, 1)
    sample = lambda shape: torch.rand(shape, generator=rng)
    road = inside * ((.45 + .55 * sample(inside.shape)) * (sample(inside.shape) > .20))
    line_distance = (offset - .5 - (offset - .5).round()).abs() * width
    dash = (X + 5 * sample((count, 1, 1))).remainder(6) < 3.8
    markings = (1 - line_distance / .44).clamp_min(0) * dash * inside
    strength = torch.where(mode == 0, .76, torch.where(mode == 1, .12, 0.0))
    markings *= strength * (.4 + .6 * sample(markings.shape))
    median = (1 - (offset - edge_left).abs() * width / .54).clamp_min(0)
    median *= (.52 + .38 * sample(median.shape))
    road += (sample(road.shape) < .02) * .2
    target = torch.cat((lateral + 2 * slope + 2 * curvature, slope + 5 * curvature,
                        torch.atan2(lateral + 8 * slope + 32 * curvature, torch.full_like(slope, 8.))), dim=2)[:, 0]
    return torch.stack((road, markings, median), dim=1), target * SCALE


def depict_topologies(rng, lateral, heading, curvature, width, left, right, mode, *, sparse_centerlines=False):
    """Generate shared-centerline streets and outer lanes of divided roads."""
    evidence, target = depict(rng, lateral, heading, curvature, width, left, right, mode)
    count = len(lateral)
    sample = lambda shape: torch.rand(shape, generator=rng)
    column = lambda values: torch.as_tensor(values, dtype=torch.float32).reshape(-1, 1, 1)
    divided = column(mode) >= 3
    mirrored = ((column(left) + column(right)).remainder(2) == 0)
    position = column(lateral) + X * column(heading).tan() + .5 * column(curvature) * X.square()
    distance = (Y - position) * torch.where(mirrored, -1, 1)
    width = column(width)
    shoulder = .15 + 3.45 * (width * 1.7 + column(left) / 3).remainder(1)
    lanes = 2 + column(right)
    low = torch.where(divided, -(lanes - .5) * width - shoulder, -1.5 * width - .12)
    high = .5 * width + torch.where(divided, shoulder, .12)
    road = ((distance - low) / .5 + .5).clamp(0, 1) * ((high - distance) / .5 + .5).clamp(0, 1)
    strength = torch.where(column(mode) == 0, .8,
                           torch.where((column(mode) == 1) | (column(mode) == 3), .12, 0.0))
    offset = distance / width - .5
    line = (1 - (offset - offset.round()).abs() * width / .50).clamp_min(0)
    outer = distance > .18 * width
    dash = (X + 6 * sample((count, 1, 1))).remainder(7.5) < 3.5
    paint = strength * (outer | (divided & dash)) * line * road
    center = (1 - (distance + .5 * width).abs() / .52).clamp_min(0) * ~divided
    shape = road.shape
    updated = torch.stack((
        road * (.47 + .53 * sample(shape)) * (sample(shape) > .19) + (sample(shape) < .02) * .22,
        paint * (.35 + .65 * sample(shape)),
        center * (.42 + .52 * sample(shape)) * (sample(shape) > .18),
    ), dim=1)
    existing = (column(left)[:, None] == 0) & ~divided[:, None]
    rendered = torch.where(existing, evidence, updated)
    if sparse_centerlines:
        phase = 10 * sample((count, 1, 1))
        visible = ((X + phase).remainder(9.0) < 4.5) & (X >= (2.5 + 4 * sample((count, 1, 1))))
        visible = visible & (sample(rendered[:, 2].shape) > .2)
        rendered[:, 2] *= torch.where(sample((count, 1, 1)) < .85, visible, True)
    return rendered, target


def synthetic(rng, count, *, road_topologies=False, sparse_centerlines=False):
    uniform = lambda low, high: low + (high - low) * torch.rand(count, generator=rng)
    render = partial(depict_topologies, sparse_centerlines=sparse_centerlines) if road_topologies else depict
    modes = TOPOLOGY_MODES if road_topologies else MODES
    return render(rng, uniform(-1.55, 1.55), uniform(-.24, .24), uniform(-.018, .018),
                  uniform(3.15, 3.85), torch.randint(0, 3, (count,), generator=rng),
                  torch.randint(0, 3, (count,), generator=rng), torch.randint(0, len(modes), (count,), generator=rng))


def perturb(images, target, rng, *, mirror_native, road_topologies=False):
    count, _, rows, columns = images.shape
    shift = (torch.rand(count, generator=rng) - .5) * 1.5
    tilt = (torch.rand(count, generator=rng) - .5) * .20
    y = (torch.arange(columns) + .5) * 2 / columns - 1
    x = (torch.arange(rows) + .5) * 2 / rows - 1
    change = shift[:, None, None] + tilt[:, None, None] * X
    half_width = columns * VOXEL_EDGE[1] / 2
    grid = torch.stack(((y.reshape(1, 1, -1) - change / half_width).expand(count, rows, columns),
                        x.reshape(1, -1, 1).expand(count, rows, columns)), dim=-1)
    evidence = F.grid_sample(images, grid, align_corners=False)
    fade = torch.rand(count, generator=rng)
    if road_topologies:
        strength = torch.where(fade > .65, 1., torch.where(fade > .25, .12, fade * .30))
    else:
        strength = torch.where(fade > .50, 1., fade * 2)
    evidence[:, 1] *= strength[:, None, None]
    pose = target / SCALE
    pose[:, 0] += shift + 2 * tilt
    pose[:, 1] += tilt
    pose[:, 2] = torch.atan((8 * pose[:, 2].tan() + shift + 8 * tilt) / 8)
    if mirror_native:
        mirror = torch.rand(count, generator=rng) < .5
        evidence[mirror] = evidence[mirror].flip(-1)
        pose[mirror] *= -1
    return evidence, pose * SCALE


@torch.inference_mode()
def pose_error(model, images, labels):
    error = (model(images) - labels).abs() / SCALE
    return error.mean(0).tolist()


def fit_encoder(native, out, steps, pretrain, holdout, native_batch, mirror_native, *, road_topologies, source,
                sparse_centerlines=False):
    rng = torch.Generator().manual_seed(17841)
    with np.load(native, allow_pickle=False) as f:
        evidence = torch.from_numpy(f["evidence"]).float() / 255
        targets = torch.from_numpy(f["targets"])
        seeds = torch.from_numpy(f["seed"])
        withheld = torch.from_numpy(np.isin(f["seed"], holdout))
    images, poses = evidence[~withheld], targets[~withheld]
    validation, target = evidence[withheld], targets[withheld]
    if not len(images) or not len(validation):
        raise ValueError("Need separate labelled training and validation routes.")
    draw = partial(synthetic, road_topologies=road_topologies, sparse_centerlines=sparse_centerlines)
    synthetic_validation = draw(torch.Generator().manual_seed(73144), 512)
    model = VoxelLaneEncoder()
    payload = torch.load(source, weights_only=True)
    old_encoder = {key.removeprefix("voxel_lane."): value for key, value in payload["policy"].items()
                   if key.startswith("voxel_lane.")}
    if old_encoder:
        model.load_state_dict(old_encoder)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008 if old_encoder else .002)
    faded_validation = validation.clone()
    faded_validation[:, 1] *= .12
    sampling = None
    if road_topologies:
        groups = seeds[~withheld]
        _, inverse, sizes = groups.unique(return_inverse=True, return_counts=True)
        sampling = 1 / sizes[inverse].float()
    history = {"training_exposures": len(images), "withheld_exposures": len(validation),
               "withheld_seeds": holdout, "synthetic_pretraining_steps": pretrain,
               "native_batch_size": native_batch, "mirror_native": mirror_native,
               "road_topologies": road_topologies, "sparse_centerlines": sparse_centerlines,
               "encoder_initialized_from_checkpoint": bool(old_encoder),
               "epochs": []}
    best = float("inf")
    for step in range(1, steps + 1):
        if step <= pretrain:
            samples, label = draw(rng, 128)
        else:
            pick = (torch.multinomial(sampling, native_batch, replacement=True, generator=rng) if sampling is not None
                    else torch.randint(len(images), (native_batch,), generator=rng))
            actual, actual_target = perturb(images[pick], poses[pick], rng, mirror_native=mirror_native,
                                            road_topologies=road_topologies)
            sim, sim_target = draw(rng, 128 - native_batch)
            samples, label = torch.cat((actual, sim)), torch.cat((actual_target, sim_target))
        estimate = model(samples)
        loss = F.smooth_l1_loss(estimate, label, beta=.18)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            physical = pose_error(model, validation, target)
            generated = pose_error(model, *synthetic_validation)
            row = {"steps": step, "physical_mae": physical, "generated_mae": generated}
            if road_topologies:
                faded = pose_error(model, faded_validation, target)
                row["faded_physical_mae"] = faded
                physical = [(original + 2 * dimmed) / 3 for original, dimmed in zip(physical, faded, strict=True)]
            history["epochs"].append(row)
            rank = physical[0] + 3 * physical[2] + (2 - native_batch / 64) * (generated[0] + 3 * generated[2])
            if step > pretrain and rank < best:
                best = rank
                history["selected_steps"] = step
                torch.save(model.state_dict(), out / "lane-encoder.pt")
            write_json(out / "encoder.json", history)
            print(row, flush=True)
    model.load_state_dict(torch.load(out / "lane-encoder.pt", weights_only=True))
    return model.eval()


def dynamics_class(base, encoder, *, road_topologies=False, sparse_centerlines=False):
    render = partial(depict_topologies, sparse_centerlines=sparse_centerlines) if road_topologies else depict
    modes = TOPOLOGY_MODES if road_topologies else MODES

    class VoxelDynamics(base):
        def __init__(self, count, seed, *, mode=None, **kwargs):
            self.mode = mode
            self.visibility = np.zeros(count, dtype=int)
            self.width = np.zeros(count)
            self.left = np.zeros(count, dtype=int)
            self.right = np.zeros(count, dtype=int)
            self.render_rng = torch.Generator().manual_seed(seed + 312)
            super().__init__(count, seed, **kwargs)

        def _start(self, mask):
            super()._start(mask)
            count = int(mask.sum())
            self.width[mask] = self.rng.uniform(3., 4., count)
            self.left[mask] = self.rng.integers(0, 3, count)
            self.right[mask] = self.rng.integers(0, 3, count)
            self.visibility[mask] = self.mode if self.mode is not None else self.rng.integers(0, len(modes), count)

        @torch.inference_mode()
        def _observe(self):
            fresh = self.ticks % self.exposure_period == 0
            if fresh.any():
                image, _ = render(self.render_rng, -self.lateral[fresh], -self.heading[fresh],
                                  self.curvature[fresh], self.width[fresh], self.left[fresh],
                                  self.right[fresh], self.visibility[fresh])
                self.data[fresh, :3] = encoder(image).numpy()
            self.data[:, 3] = np.minimum(1, self.speed / MAX_SPEED)
            self.data[:, 4] = self.wheel / np.deg2rad(STEERING_ANGLE_SCALE_DEG)
            self.data[:, 5] = self.regen / REGEN_DECEL_MPS2
            return self.data.copy()
    return VoxelDynamics


@torch.inference_mode()
def measure(policy, dynamics, mode, limit, *, seed=34174):
    env = dynamics(192, seed, evaluation=True, period=7, mode=mode, steering_limit=limit, horizon=240)
    obs = env.reset()
    passed = np.ones(env.num_envs, dtype=bool)
    unrecovered = np.ones(env.num_envs, dtype=bool)
    departures = np.zeros(env.num_envs, dtype=bool)
    for tick in range(env.horizon):
        commands = policy.get_distribution(torch.from_numpy(obs)).distribution.mean.numpy()
        obs, _, done, info = env.step(commands)
        lateral = np.abs(env.lateral)
        for i in np.flatnonzero(done):
            lateral[i] = abs(info[i]["terminal_lateral_m"])
            departures[i] |= not info[i]["TimeLimit.truncated"]
        inside = lateral <= .30
        if tick < 60:
            unrecovered &= ~inside
        if tick >= env.horizon - 20:
            passed &= inside
    return {"count": env.num_envs, "departures": int(departures.sum()),
            "recovered_and_held": int((passed & ~unrecovered & ~departures).sum())}


def load_steering_head(policy, state):
    first = policy.mlp_extractor.policy_net[0]
    last = policy.action_net[0]
    with torch.no_grad():
        first.weight.copy_(state["head.0.weight"][-LANE_CONTROL_HIDDEN:, -LANE_CONTROL_INPUTS:])
        first.bias.copy_(state["head.0.bias"][-LANE_CONTROL_HIDDEN:])
        last.weight.copy_(state["head.2.weight"][0:1, -LANE_CONTROL_HIDDEN:])
        last.bias.copy_(state["head.2.bias"][:1])


def save_steering_head(policy, state):
    first = policy.mlp_extractor.policy_net[0]
    last = policy.action_net[0]
    state["head.0.weight"][-LANE_CONTROL_HIDDEN:, -LANE_CONTROL_INPUTS:] = first.weight.detach()
    state["head.0.bias"][-LANE_CONTROL_HIDDEN:] = first.bias.detach()
    state["head.2.weight"][0:1, -LANE_CONTROL_HIDDEN:] = last.weight.detach()
    state["head.2.bias"][:1] = last.bias.detach()


def train_steering(source, encoder, out, rounds, ground_projection, *, road_topologies=False, sparse_centerlines=False):
    definitions = runpy.run_path(str(Path(__file__).with_name("train-lane-ppo.py")))
    payload = torch.load(source, weights_only=True)
    if payload.get("lane_pose_context") not in (LANE_POSE_CONTEXT, VOXEL_LANE_CONTEXT):
        raise ValueError("The source must supply the previously learned lane-pose steering head.")
    state = payload["policy"]
    limit = payload["steering_limit"]
    dynamics = dynamics_class(definitions["LaneDynamics"], encoder, road_topologies=road_topologies,
                              sparse_centerlines=sparse_centerlines)
    modes = TOPOLOGY_MODES if road_topologies else MODES
    env = dynamics(24, 81714, period=7, steering_limit=limit, steer_cost=.5, change_cost=.4)
    agent = PPO(definitions["BoundedSteering"], env, seed=81714, n_steps=112, batch_size=192, n_epochs=4,
                learning_rate=.00010, gamma=.99, target_kl=.018,
                policy_kwargs={"activation_fn": nn.SiLU, "net_arch": {"pi": [LANE_CONTROL_HIDDEN], "vf": [64, 64]},
                               "log_std_init": -3.8, "steering_limit": limit})
    load_steering_head(agent.policy, state)
    history = {"rounds": []}
    best = None
    for round_number in range(rounds + 1):
        if round_number:
            agent.learn(26880, reset_num_timesteps=False)
        scores = {label: measure(agent.policy, dynamics, mode, limit) for mode, label in enumerate(modes)}
        history["rounds"].append({"steps": agent.num_timesteps, "evaluation": scores})
        rank = (-sum(row["departures"] for row in scores.values()),
                sum(row["recovered_and_held"] for row in scores.values()))
        if best is None or rank > best:
            best = rank
            history["selected_steps"] = agent.num_timesteps
            payload["lane_pose_context"] = VOXEL_LANE_CONTEXT
            payload["voxel_ground_projection"] = ground_projection
            state.update({f"voxel_lane.{key}": value for key, value in encoder.state_dict().items()})
            save_steering_head(agent.policy, state)
            pending = out / "candidate.pending.pt"
            torch.save(payload, pending)
            pending.replace(out / "candidate.pt")
        write_json(out / "ppo.json", history)
        print(history["rounds"][-1], flush=True)
    SemanticDriver(out / "candidate.pt", "cpu", load_perception=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder-steps", type=int, default=1000)
    parser.add_argument("--synthetic-pretraining", type=int, default=0)
    parser.add_argument("--holdout", type=int, nargs="+", default=[37511, 41025])
    parser.add_argument("--native-batch", type=int, default=64)
    parser.add_argument("--mirror-native", action="store_true")
    parser.add_argument("--road-topologies", action="store_true",
                        help="Learn from shared centerlines and divided roads with varying shoulders.")
    parser.add_argument("--sparse-centerlines", action="store_true",
                        help="Simulate dashed centerlines, the camera blind region, and partial visibility.")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if min(args.encoder_steps, args.rounds) < 1:
        parser.error("Training steps and rounds must be positive.")
    if not 0 <= args.synthetic_pretraining < args.encoder_steps:
        parser.error("Synthetic pretraining must be shorter than total encoder training.")
    if not 1 <= args.native_batch < 128:
        parser.error("Each training batch needs both camera and synthetic observations.")
    if args.sparse_centerlines and not args.road_topologies:
        parser.error("Sparse centerlines require the road topologies dataset.")
    torch.set_num_threads(2)
    torch.manual_seed(17840)
    args.output.mkdir(parents=True, exist_ok=False)
    encoder = fit_encoder(args.native, args.output, args.encoder_steps, args.synthetic_pretraining,
                          args.holdout, args.native_batch, args.mirror_native, road_topologies=args.road_topologies,
                          source=args.checkpoint, sparse_centerlines=args.sparse_centerlines)
    with np.load(args.native, allow_pickle=False) as data:
        grounds = data["ground_projection"].item() if "ground_projection" in data else False
    train_steering(args.checkpoint, encoder, args.output, args.rounds, grounds, road_topologies=args.road_topologies,
                   sparse_centerlines=args.sparse_centerlines)


if __name__ == "__main__":
    main()
