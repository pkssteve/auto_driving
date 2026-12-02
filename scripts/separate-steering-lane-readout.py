"""Preserve learned pedal features while installing a newly trained steering lane readout."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from avlab.semantic_world import STEERING_LANE_READOUT, SemanticDriver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--steering", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    torch.set_num_threads(1)
    base = torch.load(args.reference, map_location="cpu", weights_only=True)
    trained = torch.load(args.steering, map_location="cpu", weights_only=True)
    driver = SemanticDriver(args.reference, "cpu", load_perception=False)
    if driver.policy.voxel_lane is None or driver.policy.steering_lane_readout is not None:
        parser.error("The reference needs one shared voxel lane readout.")
    index = len(driver.policy.voxel_lane.layers) - 1
    readout = f"voxel_lane.layers.{index}"
    replace = {f"{readout}.weight", f"{readout}.bias"}
    for field in ("policy", "scene"):
        a, b = base[field], trained[field]
        if a.keys() != b.keys() or any(
            not torch.equal(value, b[key]) for key, value in a.items()
            if field == "scene" or key not in replace
        ):
            parser.error("The steering checkpoint must differ only in the final voxel lane readout.")
    for parameter in ("weight", "bias"):
        base["policy"][f"steering_lane_readout.{parameter}"] = trained["policy"][f"{readout}.{parameter}"]
    base["steering_lane_readout"] = STEERING_LANE_READOUT
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(base, temporary)
        SemanticDriver(temporary, "cpu", load_perception=False)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
