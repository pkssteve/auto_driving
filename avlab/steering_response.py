"""Feature definitions for observed CARLA front-wheel response."""

import numpy as np


WHEEL_FEATURES = ("angle", "command", "previous", "angle_speed", "command_speed")


def wheel_features(angle_deg, command, previous_command, speed_mps, names):
    speed = np.asarray(speed_mps) / 6.
    fields = {"angle": angle_deg, "command": command, "previous": previous_command,
              "angle_speed": angle_deg * speed, "command_speed": command * speed}
    return np.stack([fields[name] for name in names], axis=-1)
