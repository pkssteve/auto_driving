"""Refine obstacle confidence with synchronized 3D supervision and contextual features."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F

from avlab.camera_rig import MAX_DEPTH_METERS
from avlab.metrics import write_json
from avlab.semantic_labels import CLASSES, OBSTACLE, OTHER
from avlab.semantic_world import SemanticDriver


@torch.no_grad()
def examples(driver, records, road_region):
    scene, fusion = driver.scene, driver.scene.obstacle_fusion
    verifier = fusion.verification
    fusion.verification = None
    rows = []
    try:
        for rgb, centimetres, tags in records:
            images = torch.from_numpy(rgb).unsqueeze(0)
            depth, probabilities = scene.surfaces(images)
            geometry = scene.depth.reconstruct(depth)
            captured = []

            def retain_inputs(_, arguments, context):
                captured.append((arguments, context))

            handle = fusion.register_forward_pre_hook(retain_inputs, with_kwargs=True)
            try:
                pre = scene.surface_semantics(images, depth, probabilities, geometry=geometry,
                                              ground=driver.voxel_ground_projection)[:, OBSTACLE]
            finally:
                handle.remove()
            ((original, calibrated, spatial, road), nearby), = captured
            local = fusion.features(original, calibrated, spatial, road)
            active, inputs = fusion.verification_features(original, calibrated, pre, local)
            context = fusion.surrounding_features(original, calibrated, nearby["pedestrian"], nearby["vehicle"])
            scene_ids = active.nonzero(as_tuple=True)[0]
            context_hidden = fusion.verification_context[:-1](context)[scene_ids]
            gain = fusion.verification_context[-1](context_hidden).flatten().clamp(0., 1.)
            measured = torch.from_numpy(centimetres.astype(np.float32)).unsqueeze(0).div(100).clamp(.25, MAX_DEPTH_METERS)
            label = torch.from_numpy(tags).long().unsqueeze(0)
            truth = scene.project(measured, torch.where(label < len(CLASSES), label, OTHER))[:, OBSTACLE] > 0
            agreement = F.max_pool3d(truth.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()
            confidence = pre[active].float()
            hidden = verifier[:-1](inputs)
            rows.append((hidden, context_hidden, gain, confidence, road_region.expand_as(truth)[active], agreement[active]))
    finally:
        fusion.verification = verifier
    return tuple(torch.cat(values) for values in zip(*rows, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "held-native"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train-recordings", "validation-recordings"):
        parser.add_argument(f"--{name}", type=Path, required=True, action="append")
    for name in ("train-native", "validation-native"):
        parser.add_argument(f"--{name}", type=Path, default=[], action="append")
    parser.add_argument("--steps", default=160, type=int)
    parser.add_argument("--train-context", action="store_true",
                        help="Adapt the final context readout as well as the voxel readout.")
    args = parser.parse_args()
    if args.steps < 60:
        parser.error("Choose at least 60 optimization steps.")
    groups = (*args.train_recordings, *args.validation_recordings, *args.train_native, *args.validation_native,
              args.held_native)
    if len({path.resolve() for path in groups}) != len(groups):
        parser.error("Training, validation, and held recordings must be distinct.")
    torch.set_num_threads(1)
    here = Path(__file__).parent
    helper = runpy.run_path(str(here / "train-foreground-surfaces.py"))
    audit = runpy.run_path(str(here / "diagnose-foreground.py"))
    score = runpy.run_path(str(here / "refine-obstacle-reconstruction.py"))["evaluate"]
    x, y, z = audit["axes"]("cpu")
    road = (((z >= -.5) & (z < 2.25))[:, None, None]
            & ((x >= 2.25) & (x < 18.))[:, None] & (abs(y) <= 1.5))
    driver = SemanticDriver(args.checkpoint, "cpu")
    fusion = driver.scene.obstacle_fusion
    if fusion is None or fusion.verification is None or fusion.verification_context is None:
        parser.error("Provide an existing contextual obstacle verification checkpoint.")
    bank = [record for path in args.train_recordings for record in helper["recorded_samples"](path, 14)]
    val = [record for path in args.validation_recordings for record in helper["recorded_samples"](path, 12)]
    bank.extend(record for path in args.train_native for record in helper["native_capture"](path)[1])
    val.extend(record for path in args.validation_native for record in helper["native_capture"](path)[1])
    if not bank or not val:
        parser.error("Provide labelled scenes in both splits.")
    hidden, context_hidden, gain, confidence, inside, supported = examples(driver, bank, road)
    correct = (inside & supported & (confidence >= 20.)).nonzero().flatten()
    false = (inside & ~supported & (confidence >= 36.)).nonzero().flatten()
    fringe = (~inside & (confidence >= 20.)).nonzero().flatten()
    if not len(correct) or not len(false) or not len(fringe):
        parser.error("Need a scene with confirmed obstacles, unsupported obstacles, and surrounding examples.")

    layer = fusion.verification[-1]
    context_layer = fusion.verification_context[-1]
    initial = {name: weight.detach().clone() for name, weight in layer.state_dict().items()}
    initial_context = {name: weight.detach().clone() for name, weight in context_layer.state_dict().items()}
    with torch.no_grad():
        prior = (layer(hidden).flatten() * gain).clamp(0., .92)
    baseline = score(driver, val, audit["corridor"])
    reports = {"baseline": baseline, "rounds": [], "train_scenes": len(bank), "validation_scenes": len(val),
               "supported_examples": len(correct), "unsupported_examples": len(false), "anchor_examples": len(fringe),
               "training_recordings": [str(path) for path in args.train_recordings],
               "validation_recordings": [str(path) for path in args.validation_recordings],
               "train_native": [str(path) for path in args.train_native],
               "validation_native": [str(path) for path in args.validation_native],
               "train_context": args.train_context,
               "median_context_gain_in_corridor": float(gain[inside].median())}
    args.output.mkdir(parents=True, exist_ok=False)
    best = None
    for label, keep_weight in (("balanced", 1.0), ("preserve", 2.4)):
        layer.load_state_dict(initial)
        context_layer.load_state_dict(initial_context)
        trainable = list(layer.parameters())
        if args.train_context:
            trainable.extend(context_layer.parameters())
        optimizer = torch.optim.AdamW(trainable, lr=.003, weight_decay=.003)
        rng = torch.Generator().manual_seed(59103)
        for step in range(1, args.steps + 1):
            indices = (correct[torch.randint(len(correct), (288,), generator=rng)],
                       false[torch.randint(len(false), (432,), generator=rng)],
                       fringe[torch.randint(len(fringe), (304,), generator=rng)])
            _, _, anchor = indices
            if args.train_context:
                raw_gains = [context_layer(context_hidden[index]).flatten() for index in indices]
                active_gains = [value + (value.clamp(0., 1.) - value).detach() for value in raw_gains]
            else:
                active_gains = [gain[index] for index in indices]
            strong, weak, protect = [layer(hidden[index]).flatten() * strength
                                     for index, strength in zip(indices, active_gains, strict=True)]
            loss = keep_weight * strong.clamp_min(0.).square().mean()
            loss += (.92 - weak).clamp_min(0.).square().mean()
            loss += .7 * (protect.clamp(0., .92) - prior[anchor]).square().mean()
            loss += .015 * (layer.weight - initial["weight"]).square().mean()
            if args.train_context:
                loss += .015 * (context_layer.weight - initial_context["weight"]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step not in (args.steps // 2, args.steps):
                continue
            measured = score(driver, val, audit["corridor"])
            actual, before = measured["36"], baseline["36"]
            eligible = (actual["near_truth_voxels"] >= before["near_truth_voxels"]
                        and actual["unsupported_beyond_one_voxel"] < before["unsupported_beyond_one_voxel"]
                        and measured["72"]["near_truth_voxels"] >= baseline["72"]["near_truth_voxels"])
            row = {"variant": label, "step": step, "validation": measured, "qualifies": eligible}
            reports["rounds"].append(row)
            rank = (actual["unsupported_beyond_one_voxel"], -actual["near_truth_voxels"])
            if eligible and (best is None or rank < best[0]):
                updates = [{key: value.detach().clone() for key, value in part.state_dict().items()}
                           for part in (layer, context_layer)]
                best = rank, label, step, updates
            write_json(args.output / "training.json", reports)
            print(row, flush=True)
    _, held = helper["native_capture"](args.held_native)
    layer.load_state_dict(initial)
    context_layer.load_state_dict(initial_context)
    reports["held_before"] = score(driver, held, audit["corridor"])
    if best is None:
        reports.update(selected=None, held_after=reports["held_before"])
    else:
        _, label, step, states = best
        layer.load_state_dict(states[0])
        context_layer.load_state_dict(states[1])
        reports.update(selected={"variant": label, "step": step}, held_after=score(driver, held, audit["corridor"]))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    payload["scene"] = driver.scene.state_dict()
    pending = args.output / "candidate.pending"
    torch.save(payload, pending)
    pending.replace(args.output / "candidate.pt")
    write_json(args.output / "training.json", reports)


if __name__ == "__main__":
    main()
