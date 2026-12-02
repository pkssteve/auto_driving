"""Adapt only the steering lane encoder to observed semantic 3D road surfaces."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.lane_steering import LANE_CONTROL_HIDDEN, LANE_CONTROL_INPUTS
from avlab.metrics import write_json
from avlab.semantic_world import SemanticDriver
from avlab.voxel_lane import lane_volume


def recorded_drive(folder, annotations):
    report = json.loads((folder / "report.json").read_text())
    with np.load(folder / "reconstructed.npz", allow_pickle=False) as scene:
        source = scene["source"].item()
        matches = [row for row in report["results"]
                   if source == f"{row['scenario']}-{row['controller']}-{row['seed']}-cameras.npz"]
        if len(matches) != 1:
            raise ValueError(f"Expected one episode for {source} in {folder / 'report.json'}.")
        telemetry = annotations["supported_states"](matches[0], report["dt_s"])
        if len(telemetry) != len(scene["speed"]) + 1:
            raise ValueError(f"Telemetry and scene have different lengths in {folder}.")
        images = lane_volume(torch.from_numpy(scene["semantics"]))
        poses = [annotations["target"](telemetry[tick]) for tick in scene["ticks"]]
    return images, torch.as_tensor(np.asarray(poses, dtype=np.float32))


def read_archive(path, holdout, ground_projection):
    with np.load(path, allow_pickle=False) as data:
        if data["ground_projection"].item() != ground_projection:
            raise ValueError("The archived 3D projection must match the driving checkpoint.")
        fields = torch.from_numpy(data["evidence"]).float() / 255
        targets = torch.from_numpy(data["targets"])
        withheld = np.isin(data["seed"], holdout)
    if not withheld.any() or withheld.all():
        raise ValueError("The archive must supply separate training and withheld routes.")
    return (fields[~withheld], targets[~withheld]), (fields[withheld], targets[withheld])


def read_surround(capture, driver, annotations):
    samples = list(annotations["surround_samples"](driver.scene, capture, driver.voxel_ground_projection))
    images, poses, rows = zip(*samples, strict=True)
    return (torch.from_numpy(np.stack(images)).float() / 255,
            torch.as_tensor(np.asarray(poses, dtype=np.float32)), rows)


def without_paint(evidence, *, centerline=False):
    faded = evidence.clone()
    faded[:, 1] = 0
    if centerline:
        faded[:, 2] = 0
    return faded


def sample_recordings(data, count, rng, perturb, *, mirror, paint_dropout, weights=None,
                      centerline_dropout=0., centerline_rng=None):
    images, targets = data
    if weights is None:
        indices = torch.randint(len(images), (count,), generator=rng)
    else:
        indices = torch.multinomial(weights, count, replacement=True, generator=rng)
    source, labels = images[indices], targets[indices]
    shifted, shifted_labels = perturb(source, labels, rng, mirror_native=mirror, road_topologies=True)
    original = torch.rand(count, generator=rng) < .25
    shifted[original], shifted_labels[original] = source[original], labels[original]
    mask = torch.rand(count, generator=rng) < paint_dropout
    shifted[mask, 1] = 0
    if centerline_dropout:
        centerline = torch.rand(count, generator=centerline_rng) < centerline_dropout
        shifted[centerline, 2] = 0
    return shifted, shifted_labels


@torch.inference_mode()
def evaluate(encoder, groups, scale):
    results = {}
    for name, (images, targets) in groups.items():
        error = (encoder(images) - targets) / scale
        results[name] = {"exposures": len(images), "mae": error.abs().mean(0).tolist(),
                         "bias": error.mean(0).tolist()}
    return results


def rank_scores(scores, *, balance_routes=False):
    weights = np.array([1.0, 4.0, 4.0])
    losses = {name: float(weights @ row["mae"]) for name, row in scores.items()}
    route_losses = [loss for name, loss in losses.items() if name.startswith("validation/")]
    score = np.mean(route_losses) + .35 * (losses["archive"] + losses["archive_no_paint"]) / 2
    if balance_routes:
        score += .5 * max(route_losses)
    return score


def write_checkpoint(payload, encoder, output):
    if payload.get("steering_lane_readout"):
        payload["policy"].update({f"steering_lane_readout.{key}": weight
                                  for key, weight in encoder.layers[-1].state_dict().items()})
    else:
        payload["policy"].update({f"voxel_lane.{key}": weight for key, weight in encoder.state_dict().items()})
    temporary = output.with_suffix(".pending")
    torch.save(payload, temporary)
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "archive", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("train-drive", "validation-drive", "test-drive", "preserve-drive", "surround-capture"):
        parser.add_argument(f"--{key}", type=Path, action="append", default=[])
    parser.add_argument("--holdout-seed", type=int, nargs="+", default=[37511, 41025])
    parser.add_argument("--validation-site", type=float, action="append", default=[],
                        help="Withhold this OpenDRIVE distance from the surround captures.")
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--preserve-weight", type=float, default=.8,
                        help="Weight for preserving the previous encoder on archived observations.")
    parser.add_argument("--learning-rate", type=float, default=.00035)
    parser.add_argument("--readout-only", action="store_true",
                        help="Train only the last lane-pose layer and retain the learned 3D features.")
    parser.add_argument("--balance-routes", action="store_true",
                        help="Sample recordings equally and include the worst validation group in checkpoint selection.")
    parser.add_argument("--centerline-dropout", type=float, default=0.,
                        help="Remove centerline evidence from a fraction of reconstructed training observations.")
    parser.add_argument("--evaluate-without-markings", action="store_true",
                        help="Also evaluate the held recorded views with only road surface evidence.")
    parser.add_argument("--road-surface-selection-weight", type=float, default=0.,
                        help="Relative weight of validation with both markings removed when selecting a checkpoint.")
    args = parser.parse_args()
    if not args.validation_drive or not (args.train_drive or args.surround_capture) or args.steps < 1:
        parser.error("Provide a recorded validation drive, adaptation data, and positive training steps.")
    if not np.isfinite(args.preserve_weight) or args.preserve_weight < 0:
        parser.error("The preservation weight must be finite and nonnegative.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("The learning rate must be finite and positive.")
    if not 0. <= args.centerline_dropout <= 1.:
        parser.error("Centerline dropout must be between zero and one.")
    if not np.isfinite(args.road_surface_selection_weight) or args.road_surface_selection_weight < 0.:
        parser.error("The road-surface selection weight must be finite and nonnegative.")
    split_paths = [path.resolve() for path in
                   (*args.train_drive, *args.preserve_drive, *args.validation_drive, *args.test_drive)]
    if len(split_paths) != len(set(split_paths)):
        parser.error("Recorded drives must be unique across splits.")

    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(48017)
    centerline_rng = torch.Generator().manual_seed(48019)
    annotations = runpy.run_path(str(Path(__file__).with_name("collect-voxel-lane-data.py")))
    training = runpy.run_path(str(Path(__file__).with_name("train-voxel-lane.py")))
    scale = training["SCALE"]
    driver = SemanticDriver(args.checkpoint, "cpu", load_perception=bool(args.surround_capture))
    source = driver.policy.voxel_lane
    if source is None:
        raise ValueError("The policy must have a trained 3D lane encoder.")
    if driver.policy.steering_lane_readout is not None:
        if not args.readout_only:
            parser.error("Use --readout-only to preserve the shared lane feature layers in this checkpoint.")
        source = deepcopy(source)
        source.layers[-1].load_state_dict(driver.policy.steering_lane_readout.state_dict())
    hidden_lane_inputs = driver.policy.head[0].weight[:-LANE_CONTROL_HIDDEN, -LANE_CONTROL_INPUTS:-3]
    pedal_lane_inputs = driver.policy.head[2].weight[1:, -LANE_CONTROL_HIDDEN:]
    if torch.count_nonzero(hidden_lane_inputs) or torch.count_nonzero(pedal_lane_inputs):
        raise ValueError("The policy must have a lane encoder whose steering features do not reach the pedals.")
    archive_train, archive_check = read_archive(args.archive, args.holdout_seed, driver.voxel_ground_projection)
    focused = [recorded_drive(path, annotations) for path in args.train_drive]
    validation = {f"validation/drive_{index}": recorded_drive(path, annotations)
                  for index, path in enumerate(args.validation_drive)}
    held_sites = np.asarray(args.validation_site, dtype=float)
    matched_sites = np.zeros(len(held_sites), dtype=bool)
    for index, capture in enumerate(args.surround_capture):
        images, targets, rows = read_surround(capture, driver, annotations)
        positions = np.asarray([row["waypoint_s_m"] for row in rows])
        matches = np.isclose(positions[:, None], held_sites, rtol=0, atol=1e-3)
        matched_sites |= matches.any(axis=0)
        mask = torch.from_numpy(matches.any(axis=1))
        if mask.any():
            validation[f"validation/surround_{index}"] = without_paint(images[mask]), targets[mask]
        if not mask.all():
            focused.append((images[~mask], targets[~mask]))
    if not matched_sites.all():
        parser.error(f"No capture matched these validation sites: {held_sites[~matched_sites].tolist()}.")
    if not focused:
        parser.error("All of the adaptation exposures are withheld.")
    sampling_weights = None
    if args.balance_routes:
        sampling_weights = torch.cat([torch.full((len(images),), 1 / len(images)) for images, _ in focused])
    focused = tuple(torch.cat(parts) for parts in zip(*focused, strict=True))
    validation["archive"] = archive_check
    validation["archive_no_paint"] = without_paint(archive_check[0]), archive_check[1]
    preservation = torch.cat((archive_train[0], without_paint(archive_train[0])))
    retained_drives = [recorded_drive(path, annotations)[0] for path in args.preserve_drive]

    encoder = deepcopy(source).train().requires_grad_(True)
    if args.readout_only:
        encoder.requires_grad_(False)
        encoder.layers[-1].requires_grad_(True)
    optimizer = torch.optim.AdamW([parameter for parameter in encoder.parameters() if parameter.requires_grad],
                                  lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "candidate.pt"
    payload = torch.load(args.checkpoint, weights_only=True)
    base = evaluate(source, validation, scale)
    surface_validation = {}
    if args.evaluate_without_markings or args.road_surface_selection_weight:
        surface_validation = {name: (without_paint(evidence, centerline=True), labels)
                              for name, (evidence, labels) in validation.items()}
    report = {"training_exposures": {"recorded": len(focused[0]), "archive": len(archive_train[0])},
              "holdout_seed": args.holdout_seed, "validation_sites_m": args.validation_site,
              "preserve_weight": args.preserve_weight,
              "centerline_dropout": args.centerline_dropout,
              "road_surface_selection_weight": args.road_surface_selection_weight,
              "metric_order": ["lane_center_at_2m_m", "lane_slope_at_5m", "lookahead_angle_at_8m_rad"],
              "baseline": base, "rounds": []}
    if args.balance_routes:
        report["balance_routes"] = True
    if retained_drives:
        report["training_exposures"]["preserved_drives"] = {
            str(path): len(images) for path, images in zip(args.preserve_drive, retained_drives, strict=True)
        }
    report["learning_rate"] = args.learning_rate
    report["readout_only"] = args.readout_only
    def objective(model, measurements):
        ordinary = rank_scores(measurements, balance_routes=args.balance_routes)
        if not args.road_surface_selection_weight:
            return ordinary
        faded = evaluate(model, surface_validation, scale)
        return ordinary + args.road_surface_selection_weight * rank_scores(faded, balance_routes=args.balance_routes)

    best = objective(source, base)
    report["selected_step"] = 0
    write_checkpoint(payload, source, output)
    perturb = training["perturb"]
    for step in range(1, args.steps + 1):
        local, local_targets = sample_recordings(focused, 48, rng, perturb, mirror=False, paint_dropout=.8,
                                                  weights=sampling_weights, centerline_dropout=args.centerline_dropout,
                                                  centerline_rng=centerline_rng)
        old, old_targets = sample_recordings(archive_train, 48, rng, perturb, mirror=True, paint_dropout=.55,
                                             centerline_dropout=args.centerline_dropout, centerline_rng=centerline_rng)
        simulated, simulated_targets = training["synthetic"](rng, 32, road_topologies=True, sparse_centerlines=True)
        images = torch.cat((local, old, simulated))
        labels = torch.cat((local_targets, old_targets, simulated_targets))
        estimate = encoder(images)
        loss = F.smooth_l1_loss(estimate, labels, beta=.15)
        retained = preservation[torch.randint(len(preservation), (32,), generator=rng)]
        if retained_drives:
            preserved = retained_drives[(step - 1) % len(retained_drives)]
            retained = torch.cat((retained[:16], preserved[torch.randint(len(preserved), (16,), generator=rng)]))
        with torch.no_grad():
            preserve = source(retained)
        loss += args.preserve_weight * F.smooth_l1_loss(encoder(retained), preserve, beta=.15)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 40 == 0 or step == args.steps:
            scores = evaluate(encoder, validation, scale)
            score = objective(encoder, scores)
            row = {"step": step, "score": score, "validation": scores}
            report["rounds"].append(row)
            if score < best:
                best = score
                report["selected_step"] = step
                write_checkpoint(payload, encoder, output)
            write_json(args.output / "training.json", report)
            print(row, flush=True)

    selected = SemanticDriver(output, "cpu", load_perception=False).policy.steering_lane_pose
    blind = {str(path): recorded_drive(path, annotations) for path in args.test_drive}
    report["test"] = {"before": evaluate(source, blind, scale), "after": evaluate(selected, blind, scale)}
    if args.evaluate_without_markings:
        faded = {**surface_validation, **{name: (without_paint(evidence, centerline=True), labels)
                                          for name, (evidence, labels) in blind.items()}}
        report["road_surface_only"] = {"before": evaluate(source, faded, scale), "after": evaluate(selected, faded, scale)}
    write_json(args.output / "training.json", report)


if __name__ == "__main__":
    main()
