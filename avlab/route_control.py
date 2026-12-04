import numpy as np

from seoul_driving_env.navigation import MAX_SPEED, ROUTE_ANGLE_SCALE, STOP_GAP_SCALE

STOP_MARGIN_M = 1.7
STOP_BRAKING_GAIN = 2.5


def stop_speed_limit(gap):
    return np.minimum(MAX_SPEED, np.sqrt(STOP_BRAKING_GAIN * np.maximum(0, gap - STOP_MARGIN_M)))


def route_steering(angle):
    return np.clip(1.1 * angle, -1.0, 1.0)


def navigation_steering(nav):
    return route_steering(nav[..., 1] * ROUTE_ANGLE_SCALE)
