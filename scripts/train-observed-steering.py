"""Continue steering PPO with errors measured in camera-reconstructed 3D lanes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy
from typing import NamedTuple

import numpy as np
from stable_baselines3 import PPO
import torch
from torch import nn

from avlab.lane_steering import LANE_CONTROL_HIDDEN, LANE_CONTROL_INPUTS, LANE_POSE_SCALE
from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver
from avlab.steering_response import WHEEL_FEATURES


class DistanceProfile(NamedTuple):
    distance: np.ndarray
    residual: np.ndarray
    lookahead_curvature: np.ndarray
    road_curvature: np.ndarray
    lateral: np.ndarray
    route: tuple | str
    motion: tuple[np.ndarray, np.ndarray] | None = None


@torch.inference_mode()
def observation_errors(encoder, recordings, recorded_drive, annotations):
    errors = {}
    for path in recordings:
        images, targets = recorded_drive(path, annotations)
        error = (encoder(images) - targets).numpy()
        if not len(error) or not np.isfinite(error).all():
            raise ValueError(f"No finite lane errors in {path}.")
        errors[str(path)] = error
    return errors


@torch.inference_mode()
def distance_profiles(encoder, recordings, recorded_drive, annotations, *, include_motion=False):
    """Pair camera residuals with distance and the lane shape at the same exposures."""
    profiles = {}
    for folder in recordings:
        images, targets = recorded_drive(folder, annotations)
        with np.load(folder / "reconstructed.npz", allow_pickle=False) as scene:
            ticks, source = scene["ticks"], scene["source"].item()
        report = json.loads((folder / "report.json").read_text())
        episode, = (row for row in report["results"]
                    if source == f"{row['scenario']}-{row['controller']}-{row['seed']}-cameras.npz")
        states = annotations["supported_states"](episode, report["dt_s"])
        held = [states[tick] for tick in ticks]
        progress = np.asarray([row["ego_progress_m"] - states[0]["ego_progress_m"] for row in held])
        heading = np.asarray([row["heading_error_rad"] for row in held])
        residual = (encoder(images) - targets).numpy()
        lookahead_curve = (targets[:, 1].numpy() / LANE_POSE_SCALE[1] - np.tan(-heading)) / 5
        route = episode.get("lane_route", {})
        road_curve = lookahead_curve
        if samples := route.get("curvature_samples"):
            station = np.asarray(samples["progress_m"])
            curvature = np.asarray(samples["curvature_inv_m"])
            if (station.ndim != 1 or station.shape != curvature.shape or not len(station)
                    or not np.isfinite(station).all() or not np.isfinite(curvature).all()
                    or not np.all(np.diff(station) > 0)):
                raise ValueError(f"Invalid road curvature samples in {folder}.")
            road_curve = np.interp(progress + states[0]["ego_progress_m"], station, curvature)
        distance, index = np.unique(np.maximum.accumulate(progress), return_index=True)
        lateral = np.asarray([row["ego_lateral_m"] for row in held])
        if len(distance) < 2 or not all(np.isfinite(data).all() for data in (progress, residual, lookahead_curve, lateral)):
            raise ValueError(f"Need at least two finite, distinct observations along {folder}.")
        road, lane = (route.get(key) for key in ("start_road_id", "start_lane_id"))
        group = (report.get("town"), road, lane, episode["seed"],
                 round(states[0]["ego_progress_m"], 1)) if road is not None else str(folder)
        motion = None
        if include_motion:
            speed = np.asarray([state["ego_speed_mps"] for state in states], dtype=np.float64)
            regen = np.asarray([states[1].get("observed_regenerative_decel_mps2"),
                                *(state.get("regenerative_decel_mps2") for state in states[1:])], dtype=np.float64)
            seconds = np.asarray([0., *(state["time_s"] for state in states[1:])])
            if (not np.isfinite(speed).all() or not np.isfinite(regen).all()
                    or (speed < 0).any() or (regen < 0).any()
                    or not np.allclose(np.diff(seconds), report["dt_s"], rtol=0., atol=1e-6)
                    or not np.isclose(report["dt_s"], .05, rtol=0., atol=1e-6)):
                raise ValueError(f"Recorded motion requires nonnegative per-tick speed and regen in {folder}.")
            motion = speed, regen
        profiles[str(folder)] = DistanceProfile(distance, residual[index], lookahead_curve[index],
                                                road_curve[index], lateral[index], group, motion)
    return profiles


def distance_dynamics(base, profiles, *, pose_conditioned=False, motion_weight=0.):
    """Replay the lane shape and correlated camera errors together along each trip."""
    grouped = defaultdict(list)
    for index, profile in enumerate(profiles):
        grouped[profile.route if pose_conditioned else index].append(profile)
    groups = tuple(grouped.values())
    if motion_weight:
        if any(row.motion is None for row in profiles):
            raise ValueError("All recorded routes must include motion telemetry.")
        motion_indices = {id(row): i for i, row in enumerate(profiles)}
        group_motion = tuple(np.asarray([motion_indices[id(row)] for row in group]) for group in groups)
        lengths = np.asarray([len(row.motion[0]) for row in profiles])
        max_ticks = int(lengths.max())
        speed_traces = np.stack([np.pad(row.motion[0], (0, max_ticks - len(row.motion[0])), mode="edge")
                                 for row in profiles])
        regen_traces = np.stack([np.pad(row.motion[1], (0, max_ticks - len(row.motion[1])), mode="edge")
                                 for row in profiles])

    class DistanceDynamics(base):
        def __init__(self, count, seed, *, clean_probability=0., **kwargs):
            self.recording = np.zeros(count, dtype=int)
            self.direction = np.ones(count)
            self.use_residual = np.ones(count, dtype=bool)
            self.residual = np.zeros((count, 3), dtype=np.float32)
            self.clean_probability = clean_probability
            if motion_weight:
                self.motion_clip = np.zeros(count, dtype=np.intp)
                self.motion_rng = np.random.default_rng(np.random.SeedSequence([seed, 25291]))
            super().__init__(count, seed, **kwargs)

        def _start(self, mask):
            super()._start(mask)
            count = int(mask.sum())
            self.recording[mask] = self.rng.integers(len(groups), size=count)
            self.direction[mask] = self.rng.choice([-1., 1.], size=count)
            self.use_residual[mask] = self.rng.random(count) >= self.clean_probability
            if motion_weight:
                for group, candidates in enumerate(group_motion):
                    selected = mask & (self.recording == group)
                    self.motion_clip[selected] = self.motion_rng.choice(candidates, size=int(selected.sum()))
                clips = self.motion_clip[mask]
                self.speed[mask] = (1. - motion_weight) * self.speed[mask] + motion_weight * speed_traces[clips, 0]
                self.regen[mask] = motion_weight * regen_traces[clips, 0]

        def _advance_speed(self):
            super()._advance_speed()
            if motion_weight:
                next_tick = self.ticks + 1
                available = next_tick < lengths[self.motion_clip]
                index = self.motion_clip[available], next_tick[available]
                self.speed[available] = (1. - motion_weight) * self.speed[available] + motion_weight * speed_traces[index]
                self.regen[available] = (1. - motion_weight) * self.regen[available] + motion_weight * regen_traces[index]

        def _observe(self):
            fresh = self._fresh_exposures()
            geometry_curvature = np.zeros(self.num_envs)
            for index, group in enumerate(groups):
                mask = self.recording == index
                if not mask.any():
                    continue
                travelled = self.travelled_m[mask]
                curve = np.mean([np.interp(travelled, row.distance, row.road_curvature) for row in group], axis=0)
                self.curvature[mask] = curve * self.direction[mask]
                expose = mask & fresh
                if not expose.any():
                    continue
                position = self.travelled_m[expose]
                lookahead = [np.interp(position, row.distance, row.lookahead_curvature) for row in group]
                geometry_curvature[expose] = np.mean(lookahead, axis=0) * self.direction[expose]
                combined_sign = self.direction[expose] * self.use_residual[expose]
                lateral = self.lateral[expose] * self.direction[expose]
                offsets = np.asarray([np.interp(position, row.distance, row.lateral) - lateral for row in group])
                weights = 1. / (.10**2 + offsets**2)
                weights /= weights.sum(axis=0)
                for field in range(3):
                    residual = np.asarray([np.interp(position, row.distance, row.residual[:, field]) for row in group])
                    self.residual[expose, field] = (residual * weights).sum(axis=0) * combined_sign
            observations = super()._observe(geometry_curvature)
            observations[:, :3] += self.residual
            return observations

    return DistanceDynamics


def recorded_dynamics(base, errors):
    """Replay full sequences of lane-observation errors in a randomized dynamics rollout."""
    width = max(map(len, errors))
    padded = np.stack([np.pad(error, ((0, width - len(error)), (0, 0)), mode="edge") for error in errors])

    class ObservedDynamics(base):
        def __init__(self, count, seed, *, clean_probability=0., **kwargs):
            self.error_recording = np.zeros(count, dtype=int)
            self.error_phase = np.zeros(count, dtype=int)
            self.error_frame = np.zeros(count, dtype=int)
            self.error_sign = np.zeros(count, dtype=np.float32)
            self.clean_probability = clean_probability
            super().__init__(count, seed, **kwargs)

        def _start(self, mask):
            super()._start(mask)
            count = int(mask.sum())
            self.error_recording[mask] = self.rng.integers(len(padded), size=count)
            self.error_phase[mask] = self.rng.integers(max(1, width // 4), size=count)
            mirror = self.rng.choice([-1., 1.], size=count)
            active = self.rng.random(count) >= self.clean_probability
            self.error_sign[mask] = mirror * active

        def _observe(self):
            observations = super()._observe()
            fresh = self._fresh_exposures()
            self.error_frame[fresh] = np.minimum(self.error_phase[fresh] + self.ticks[fresh] // self.exposure_period[fresh],
                                                 width - 1)
            observations[:, :3] += padded[self.error_recording, self.error_frame] * self.error_sign[:, None]
            return observations

    return ObservedDynamics


@torch.inference_mode()
def evaluate(policy, dynamics, seed, limit, dt, **dynamics_options):
    env = dynamics(96, seed, evaluation=True, period=7, steering_limit=limit, **dynamics_options)
    observations = env.reset()
    left_lane = np.zeros(env.num_envs, dtype=bool)
    first_recovered = np.full(env.num_envs, -1.)
    streak = np.zeros(env.num_envs, dtype=int)
    holds_end = np.ones(env.num_envs, dtype=bool)
    holds_after_3s = np.ones(env.num_envs, dtype=bool)
    total_error = np.zeros(env.num_envs)
    settled_error = 0.
    settled_ticks = centered_ticks = 0
    hold_ticks = round(1 / dt)
    recovery_ticks = round(.5 / dt) + 1
    for tick in range(1, env.horizon + 1):
        commands = policy.get_distribution(torch.from_numpy(observations)).distribution.mean.numpy()
        observations, _, done, info = env.step(commands)
        lateral = abs(env.lateral)
        for index in np.flatnonzero(done):
            lateral[index] = abs(info[index]["terminal_lateral_m"])
            left_lane[index] |= not info[index]["TimeLimit.truncated"]
        inside = (lateral <= .30) & ~left_lane
        streak = np.where(inside, streak + 1, 0)
        new_recovery = (first_recovered < 0) & (streak >= recovery_ticks)
        first_recovered[new_recovery] = (tick - recovery_ticks + 1) * dt
        if tick >= env.horizon - hold_ticks:
            holds_end &= inside
        if tick * dt >= 3.0:
            holds_after_3s &= inside
            centered_ticks += int(inside.sum())
            settled_ticks += env.num_envs
            settled_error += float(np.where(left_lane, 1.84, lateral).sum())
        total_error += np.where(left_lane, 1.84, lateral)
    env.close()
    passed = (first_recovered >= 0) & (first_recovered <= 3) & holds_end & ~left_lane
    recovery_times = np.where(first_recovered < 0, 3., first_recovered.clip(max=3.))
    return {"count": env.num_envs, "departures": int(left_lane.sum()), "recovered_and_held": int(passed.sum()),
            "mean_lateral_error_m": float(total_error.mean() / env.horizon),
            "mean_lateral_after_3s_m": settled_error / settled_ticks,
            "mean_recovery_capped_at_3s": float(recovery_times.mean()),
            "held_continuously_after_3s": int((holds_after_3s & passed).sum()),
            "centered_fraction_after_3s": centered_ticks / settled_ticks,
            "left_passed": int(passed[env.side < 0].sum()), "right_passed": int(passed[env.side > 0].sum())}


def rank(groups, *, margin_weight=0., continuous_hold=False):
    passed = [row["recovered_and_held"] / row["count"] for row in groups.values()]
    mean_error = np.mean([row["mean_lateral_error_m"] for row in groups.values()])
    centered = min(row["centered_fraction_after_3s"] for row in groups.values())
    score = .5 * min(passed) + .5 * np.mean(passed) - .20 * mean_error + margin_weight * centered
    if continuous_hold:
        sustained = [row["held_continuously_after_3s"] / row["count"] for row in groups.values()]
        recovery = np.mean([row["mean_recovery_capped_at_3s"] for row in groups.values()])
        score += .25 * min(sustained) + .25 * np.mean(sustained) - .20 * recovery
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for key in ("train-drive", "validation-drive"):
        parser.add_argument(f"--{key}", type=Path, action="append", required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--margin-cost", type=float, default=0.,
                        help="Additional training penalty for lateral error beyond 0.25 m.")
    parser.add_argument("--recovery-cost", type=float, default=0.,
                        help="Additional margin penalty during the first two seconds of a rollout.")
    parser.add_argument("--horizon-ticks", type=int,
                        help="Use a longer rollout and include continuous holding and early recovery in selection.")
    parser.add_argument("--late-offset-cost", type=float, default=0.,
                        help="Penalize squared lateral error after the first three seconds.")
    parser.add_argument("--preserve-departures", action="store_true",
                        help="Keep the initial departure count as an upper bound for each validation group.")
    parser.add_argument("--distance-profiles", action="store_true",
                        help="Replay each measured lane shape and observation error against distance travelled.")
    parser.add_argument("--pose-conditioned", action="store_true",
                        help="Weight recordings of the same lane by their proximity to the current lateral offset.")
    parser.add_argument("--recorded-motion-weight", type=float, default=0.,
                        help="Mix recorded per-tick speed and applied regen with synthetic training dynamics.")
    parser.add_argument("--validate-recorded-motion", action="store_true",
                        help="Also evaluate each held lane using its actual longitudinal telemetry.")
    parser.add_argument("--independent-start-poses", type=float, nargs=2, metavar=("OFFSET_M", "HEADING_DEG"),
                        help="Vary lateral offset and heading independently within symmetric limits.")
    parser.add_argument("--steering-response", type=float, nargs=2, default=(.36, .90), metavar=("MIN", "MAX"),
                        help="Range of the steering command fraction applied per simulator step during training.")
    parser.add_argument("--wheel-calibration", type=Path,
                        help="Use a held-out-validated front-wheel response in both training and evaluation.")
    parser.add_argument("--wheel-model", default="conditioned_and_delayed",
                        help="Model name in the recorded steering response report.")
    parser.add_argument("--exposure-dropout", type=float, default=0.,
                        help="Probability of keeping the previous reconstructed lane observation at a scheduled exposure.")
    parser.add_argument("--validation-exposure-dropout", type=float, default=0.,
                        help="Add validation rollouts with the stated probability of a missed exposure.")
    parser.add_argument("--exposure-dropout-burst", type=int, default=1,
                        help="Number of consecutive observations omitted per training interruption.")
    parser.add_argument("--validation-dropout-burst", type=int, action="append", default=[],
                        help="Also validate omissions in bursts of this length.")
    args = parser.parse_args()
    paths = [path.resolve() for path in (*args.train_drive, *args.validation_drive)]
    if args.rounds < 1 or len(set(paths)) != len(paths):
        parser.error("Use positive rounds and separate training and validation recordings.")
    if not all(np.isfinite(cost) and cost >= 0 for cost in (args.margin_cost, args.recovery_cost, args.late_offset_cost)):
        parser.error("The margin, recovery, and late offset costs must be finite and nonnegative.")
    if not 0 < args.steering_response[0] <= args.steering_response[1] <= 1:
        parser.error("The steering response range must be positive, ordered, and at most one.")
    if not all(0. <= probability < 1. for probability in (args.exposure_dropout, args.validation_exposure_dropout)):
        parser.error("Exposure dropout probabilities must be nonnegative and less than one.")
    if args.exposure_dropout_burst < 1 or any(length < 2 for length in args.validation_dropout_burst):
        parser.error("Use a positive training burst length and validation burst lengths of at least two.")
    if args.validation_dropout_burst and not args.validation_exposure_dropout:
        parser.error("Validation burst comparisons require a nonzero validation dropout rate.")
    if args.pose_conditioned and not args.distance_profiles:
        parser.error("--pose-conditioned requires --distance-profiles.")
    if not 0. <= args.recorded_motion_weight <= 1.:
        parser.error("Recorded motion weight must be between zero and one.")
    if (args.recorded_motion_weight or args.validate_recorded_motion) and not args.distance_profiles:
        parser.error("Recorded motion requires --distance-profiles.")

    torch.set_num_threads(1)
    code = Path(__file__).parent
    lab = runpy.run_path(str(code / "train-lane-ppo.py"))
    if args.horizon_ticks is not None and args.horizon_ticks < lab["HORIZON"]:
        parser.error(f"The extended horizon must be at least {lab['HORIZON']} ticks.")
    dynamics_options = {} if args.horizon_ticks is None else {"horizon": args.horizon_ticks}
    if args.wheel_calibration is not None:
        registry = json.loads(args.wheel_calibration.read_text())["models"]
        response = registry.get(args.wheel_model, {})
        names = response.get("features", [])
        weights = np.asarray(response.get("weights", []), dtype=np.float64)
        if (not names or not set(names) <= set(WHEEL_FEATURES)
                or weights.shape != (len(names),) or not np.isfinite(weights).all()):
            parser.error(f"Invalid recorded wheel model {args.wheel_model!r}.")
        dynamics_options["calibrated_wheel"] = (tuple(names), weights)
    if args.independent_start_poses is not None:
        offset, heading = args.independent_start_poses
        if not (0. < offset <= 1.25 and 0. < heading <= 10.):
            parser.error("Start pose limits must be positive and within 1.25 meters and 10 degrees.")
        dynamics_options["independent_start_poses"] = offset, np.deg2rad(heading)
    voxel = runpy.run_path(str(code / "train-voxel-lane.py"))
    adapter = runpy.run_path(str(code / "adapt-voxel-lane.py"))
    annotations = runpy.run_path(str(code / "collect-voxel-lane-data.py"))
    model = SemanticDriver(args.checkpoint, "cpu", load_perception=False)
    if model.policy.voxel_lane is None:
        raise ValueError("The source must have a 3D lane encoder.")
    payload = torch.load(args.checkpoint, weights_only=True)
    state = payload["policy"]
    hidden = state["head.0.weight"]
    output = state["head.2.weight"]
    if (torch.count_nonzero(hidden[-LANE_CONTROL_HIDDEN:, :-LANE_CONTROL_INPUTS])
            or torch.count_nonzero(output[1:, -LANE_CONTROL_HIDDEN:])
            or torch.count_nonzero(output[0, :-LANE_CONTROL_HIDDEN])):
        raise ValueError("The source must have a steering head independent of the pedal head.")
    encoder = model.policy.steering_lane_pose
    recordings = distance_profiles if args.distance_profiles else observation_errors
    rollout = distance_dynamics if args.distance_profiles else recorded_dynamics
    rollout_options = {"pose_conditioned": args.pose_conditioned} if args.distance_profiles else {}
    training_options = {"include_motion": True} if args.recorded_motion_weight else {}
    validation_options = {"include_motion": True} if args.validate_recorded_motion else {}
    training = recordings(encoder, args.train_drive, adapter["recorded_drive"], annotations, **training_options)
    validation = recordings(encoder, args.validation_drive, adapter["recorded_drive"], annotations, **validation_options)
    dynamics = lab["LaneDynamics"]
    motion_options = {"motion_weight": args.recorded_motion_weight} if args.recorded_motion_weight else {}
    recorded = rollout(dynamics, list(training.values()), **rollout_options, **motion_options)
    evaluators = {name: rollout(dynamics, [recording], **rollout_options) for name, recording in validation.items()}
    if args.validate_recorded_motion:
        evaluators.update({f"{name}/recorded-motion": rollout(dynamics, [recording], **rollout_options, motion_weight=1.)
                           for name, recording in validation.items()})
    evaluators["clean_geometry"] = dynamics
    limit = model.policy.steering_limit
    env = recorded(32, 4827, clean_probability=.20, period=7, steering_limit=limit, steer_cost=.50,
                   change_cost=.40, margin_cost=args.margin_cost, recovery_cost=args.recovery_cost,
                   late_offset_cost=args.late_offset_cost,
                   exposure_dropout=args.exposure_dropout,
                   exposure_dropout_burst=args.exposure_dropout_burst,
                   steering_response_range=args.steering_response, **dynamics_options)
    agent = PPO(lab["BoundedSteering"], env, seed=4827, n_steps=112, batch_size=224, n_epochs=4,
                learning_rate=.00022, gamma=.99, target_kl=.018,
                policy_kwargs={"activation_fn": nn.SiLU, "net_arch": {"pi": [LANE_CONTROL_HIDDEN], "vf": [64, 64]},
                               "steering_limit": limit, "log_std_init": -3.8})
    voxel["load_steering_head"](agent.policy, state)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"training_exposures": {name: len(recording.distance if args.distance_profiles else recording)
                                     for name, recording in training.items()}, "rounds": [],
              "margin_cost": args.margin_cost, "steering_response": args.steering_response,
              "wheel_calibration": ({"report": str(args.wheel_calibration), "model": args.wheel_model}
                                    if args.wheel_calibration is not None else None),
              "recovery_cost": args.recovery_cost, "horizon_ticks": env.horizon,
              "late_offset_cost": args.late_offset_cost,
              "exposure_dropout": args.exposure_dropout, "validation_exposure_dropout": args.validation_exposure_dropout,
              "exposure_dropout_burst": args.exposure_dropout_burst,
              "validation_dropout_burst": args.validation_dropout_burst,
              "preserve_departures": args.preserve_departures,
              "independent_start_poses_m_deg": args.independent_start_poses,
              "distance_profiles": args.distance_profiles, "pose_conditioned": args.pose_conditioned,
              "recorded_motion_weight": args.recorded_motion_weight,
              "validate_recorded_motion": args.validate_recorded_motion}
    best = -np.inf
    reference_departures = {}
    for index in range(args.rounds + 1):
        if index:
            agent.learn(35840, reset_num_timesteps=False)
        scores = {name: evaluate(agent.policy, test, 14327, limit, lab["DT"], **dynamics_options)
                  for name, test in evaluators.items()}
        if args.validation_exposure_dropout:
            scores.update({f"{name}/missing": evaluate(agent.policy, test, 14327, limit, lab["DT"],
                                                         exposure_dropout=args.validation_exposure_dropout,
                                                         **dynamics_options)
                           for name, test in evaluators.items()})
            for length in args.validation_dropout_burst:
                scores.update({f"{name}/missing-burst-{length}": evaluate(
                    agent.policy, test, 14327, limit, lab["DT"], exposure_dropout=args.validation_exposure_dropout,
                    exposure_dropout_burst=length, **dynamics_options) for name, test in evaluators.items()})
        score = rank(scores, margin_weight=.25 if args.margin_cost else 0.,
                     continuous_hold=args.horizon_ticks is not None)
        if index == 0:
            reference_departures = {name: row["departures"] for name, row in scores.items()}
        regressions = [name for name, row in scores.items() if row["departures"] > reference_departures[name]]
        row = {"steps": agent.num_timesteps, "score": score, "evaluation": scores,
               "departure_regressions": regressions}
        report["rounds"].append(row)
        if score > best and (not args.preserve_departures or not regressions):
            best = score
            report["selected_steps"] = agent.num_timesteps
            voxel["save_steering_head"](agent.policy, state)
            pending = args.output / "candidate.pending.pt"
            torch.save(payload, pending)
            pending.replace(args.output / "candidate.pt")
        write_json(args.output / "training.json", report)
        print(row, flush=True)
    env.close()


if __name__ == "__main__":
    main()
