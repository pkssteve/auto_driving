"""Annotate stored CARLA RGB/depth with geometry from a matched headless replay."""

import argparse
import json
from pathlib import Path

import carla
import numpy as np
from scipy.spatial import cKDTree
import torch

from avlab.camera_rig import DEPTH_STRIDE
from avlab.carla_env import CarlaEnv, target_speed
from avlab.longitudinal import speed_control_pedals
from avlab.metrics import write_json
from avlab.route_control import MAX_SPEED
from avlab.semantic_labels import CENTERLINE, LANE_LINE, OBSTACLE, PEDESTRIAN, ROAD, VEHICLE, SemanticLabels
from avlab.surround import _episode_directories


def xyz(vector):
    return (vector.x, vector.y, vector.z)


class ReplayLabels(SemanticLabels):
    def __init__(self, road_map):
        super().__init__(road_map)
        lanes = [wp for wp in road_map.generate_waypoints(0.8) if wp.lane_type == carla.LaneType.Driving]
        self.centers = np.asarray([xyz(wp.transform.location) for wp in lanes])
        self.rights = np.asarray([xyz(wp.transform.get_right_vector()) for wp in lanes])
        self.half_width = np.asarray([wp.lane_width / 2 for wp in lanes])
        self.lane_tree = cKDTree(self.centers * (1, 1, 2.5))

        lines, labels = [], []
        for wp in lanes:
            if wp.is_junction:
                continue
            right = wp.transform.get_right_vector()
            for sign, marking in ((-1, wp.left_lane_marking), (1, wp.right_lane_marking)):
                if marking is None or marking.type == carla.LaneMarkingType.NONE:
                    continue
                p = wp.transform.location + right * (sign * wp.lane_width / 2)
                lines.append(xyz(p))
                labels.append(CENTERLINE if self._is_centerline(carla.Location(*xyz(p))) else LANE_LINE)
        self.lines = np.asarray(lines)
        self.line_tree = cKDTree(self.lines * (1, 1, 2.5))
        self.line_classes = np.asarray(labels, dtype=np.uint8)
        print("Reference markings:", dict(zip(*np.unique(self.line_classes, return_counts=True))), flush=True)

    def label_recording(self, rgb, depth_cm, ego, hazard, actor_class):
        depths = depth_cm.astype(np.float32) / 100
        local = self.origins + self.rays * depths[..., None]
        world = np.asarray(ego.get_transform().get_matrix())
        points = local.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        labels = np.zeros(len(points), dtype=np.uint8)
        valid = (depths.ravel() >= 0.25) & (depths.ravel() < 40)
        ids = np.flatnonzero(valid)
        coords = points[ids]
        query = coords * (1, 1, 2.5)
        _, nearest = self.lane_tree.query(query)
        offset = coords - self.centers[nearest]
        lateral = np.abs((offset * self.rights[nearest]).sum(axis=1))
        on_road = (lateral < self.half_width[nearest] + 0.18) & (np.abs(offset[:, 2]) < 0.3)
        labels[ids[on_road]] = ROAD

        line_distance, line_ids = self.line_tree.query(query[on_road])
        # The map describes a marking trajectory, including the gaps in dashed paint.
        # Only label pixels with visible contrast in the actual recording.
        images = rgb[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE].astype(np.int16)
        intensity = images.max(axis=-1)
        local_background = (np.roll(intensity, 3, axis=2) + np.roll(intensity, -3, axis=2)) * 0.5
        yellow = (images[..., 0] - images[..., 2] > 30) & (images[..., 1] - images[..., 2] > 12)
        paint = (intensity > 100) & ((intensity - local_background > 14) | yellow)
        line_pixels = (line_distance < 0.58) & paint.ravel()[ids[on_road]]
        labels[ids[on_road][line_pixels]] = self.line_classes[line_ids[line_pixels]]

        if hazard is not None:
            box = hazard.bounding_box
            actor = np.asarray(hazard.get_transform().get_matrix())
            transform = actor @ np.asarray(carla.Transform(box.location, box.rotation).get_matrix())
            box_coords = (coords - transform[:3, 3]) @ transform[:3, :3]
            half = np.asarray(xyz(box.extent))
            inside = (np.abs(box_coords) <= half + [0.25, 0.22, 0.15]).all(axis=1)
            inside &= box_coords[:, 2] > -half[2] + 0.10
            labels[ids[inside]] = actor_class
        return labels.reshape(depth_cm.shape)


def annotate(episode, env, labeler, stride, destination):
    seed = int(episode.name.split("-")[-1])
    observation, _ = env.reset(seed=seed)
    source = {name: np.load(episode / f"{name}.npy", mmap_mode="r") for name in ("camera", "depth_cm", "nav")}
    semantics, actions, alignment = [], [], []
    classes = {"lead": VEHICLE, "pedestrian": PEDESTRIAN, "obstacle": OBSTACLE}
    while len(semantics) < len(source["nav"]):
        teacher = env.teacher_action()
        if env.steps % stride == 0:
            i = len(semantics)
            recorded = source["nav"][i]
            alignment.append(np.abs(observation[:3] - recorded))
            semantics.append(labeler.label_recording(source["camera"][i], source["depth_cm"][i], env.ego,
                                                     env.hazard, classes.get(env.scenario, 0)))
            target = target_speed(teacher[1])
            pedals = speed_control_pedals(target, recorded[0] * MAX_SPEED, regenerative=True)
            actions.append([teacher[0], pedals.accelerator,
                            max(pedals.friction_brake, 0.25) if pedals.hand_brake else pedals.friction_brake])
            if len(semantics) == len(source["nav"]):
                break
        observation, _, done, truncated, _ = env.step(teacher)
        if done or truncated:
            break
    delta = np.asarray(alignment)
    aligned = (delta < [0.07, 0.08, 0.10]).all(axis=1)
    p95 = np.percentile(delta, 95, axis=0).tolist()
    # Exclude frames in which the replay drifts away from the recording.
    if len(delta) != len(source["nav"]) or not aligned.all():
        if aligned.mean() < 0.8 or len(delta) < 0.8 * len(source["nav"]):
            print(episode.name, "rejected mismatched replay", p95, flush=True)
            return None
        start = np.flatnonzero(aligned)
    else:
        start = None
    destination.mkdir(parents=True)
    for name, array in source.items():
        if start is None:
            (destination / f"{name}.npy").symlink_to((episode / f"{name}.npy").resolve())
        else:
            np.save(destination / f"{name}.npy", array[start], allow_pickle=False)
    labels, pedals = np.asarray(semantics), np.asarray(actions, dtype=np.float32)
    if start is not None:
        labels, pedals = labels[start], pedals[start]
    np.save(destination / "semantic.npy", labels, allow_pickle=False)
    np.save(destination / "action.npy", pedals, allow_pickle=False)
    counts = np.bincount(labels.ravel(), minlength=7).tolist()
    row = {"seed": seed, "scenario": env.scenario, "frames": len(labels), "nav_alignment_p95": p95, "pixels": counts}
    print(row, flush=True)
    return row


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--port", type=int, default=2431)
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    env = CarlaEnv("Town04", "lane", port=args.port, horizon=680, randomize=True)
    try:
        labeler = ReplayLabels(env.map)
        for episode in _episode_directories(args.input):
            env.scenario = episode.parent.name
            settings = json.loads((episode.parent / "report.json").read_text())
            if settings["town"] != env.town or settings["camera_rig"] != "model-y-2025":
                raise ValueError(f"Incompatible source episode {episode}")
            stride = settings["camera_every_physics_ticks"]
            env.longitudinal_control = settings.get("longitudinal_control", "legacy")
            if env.longitudinal_control != "legacy":
                raise ValueError("Replay annotation currently expects legacy steering and speed recordings.")
            result = annotate(episode, env, labeler, stride, args.output / env.scenario / episode.name)
            if result:
                results.append(result)
    finally:
        env.close()
    write_json(args.output / "replay.json", {"town": "Town04", "source": str(args.input), "results": results})


if __name__ == "__main__":
    main()
