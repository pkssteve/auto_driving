from dataclasses import dataclass

import numpy as np


CONTROL_MODES = ("legacy", "one-pedal", "pedals")
REGEN_DECEL_MPS2 = 0.8
REGEN_FULL_SPEED_MPS = 2.0
REGEN_ONLY_SPEED_ERROR_MPS = 0.35
ACTUATION_FIELDS = ("steer", "accelerator", "friction_brake", "regenerative_decel_mps2", "hand_brake")


@dataclass(frozen=True)
class Pedals:
    accelerator: float
    friction_brake: float
    regenerative_decel_mps2: float
    hand_brake: bool = False


def released_accelerator_regen(speed_mps):
    return REGEN_DECEL_MPS2 * float(np.clip(speed_mps / REGEN_FULL_SPEED_MPS, 0, 1))


def blend_pedals(accelerator, brake, speed_mps, *, regenerative, hand_brake=False):
    friction = float(np.clip(brake, 0, 1))
    throttle = 0.0 if friction > 0 or hand_brake else float(np.clip(accelerator, 0, 1))
    regen = released_accelerator_regen(speed_mps) if regenerative and throttle == 0 else 0.0
    return Pedals(throttle, friction, regen, hand_brake)


def speed_control_pedals(target_mps, speed_mps, *, regenerative):
    error = target_mps - speed_mps
    accelerator = float(np.clip(error * 0.35, 0, 0.8))
    requested_brake = float(np.clip(-error * 0.65, 0, 1))
    hold = target_mps < 0.15 and speed_mps < 0.35
    if not regenerative:
        return Pedals(accelerator, requested_brake, 0.0, hold)
    if accelerator == 0:
        regen_fraction = released_accelerator_regen(speed_mps) / REGEN_DECEL_MPS2
        friction_error = -error - REGEN_ONLY_SPEED_ERROR_MPS * regen_fraction
        requested_brake = float(np.clip(friction_error * 0.65, 0, 1))
    return blend_pedals(accelerator, requested_brake, speed_mps, regenerative=True, hand_brake=hold)
