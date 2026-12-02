from metadrive import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy


def make_env(start_seed, count, traffic, horizon, map_blocks, expert=False):
    config = {
        "map": map_blocks,
        "num_scenarios": count,
        "start_seed": start_seed,
        "traffic_density": traffic,
        "horizon": horizon,
        "use_render": False,
        "log_level": 40,
        "out_of_road_done": True,
        "out_of_route_done": True,
        "crash_vehicle_done": True,
        "crash_object_done": True,
    }
    if expert:
        config["agent_policy"] = IDMPolicy
    return MetaDriveEnv(config)
