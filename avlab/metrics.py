import json
from collections import Counter
from pathlib import Path
from statistics import mean


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize(episodes):
    if not episodes:
        raise ValueError("Evaluation needs at least one episode.")
    return {
        "episodes": len(episodes),
        "success_rate": mean(episode["success"] for episode in episodes),
        "mean_completion": mean(episode["completion"] for episode in episodes),
        "mean_reward": mean(episode["reward"] for episode in episodes),
        "mean_steps": mean(episode["steps"] for episode in episodes),
        "outcomes": dict(Counter(episode["outcome"] for episode in episodes)),
    }


def metadrive_outcome(info):
    for flag in ("crash_human", "crash_vehicle", "crash_object", "crash_building", "crash_sidewalk", "out_of_road"):
        if info.get(flag, False):
            return flag
    return "success" if info.get("arrive_dest", False) else "timeout"
