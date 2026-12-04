"""Compatibility imports for vehicle parameters defined by the environment."""

from seoul_driving_env.electric_vehicle import (
    DRIVE_EFFICIENCY, G, GEAR_RATIO, MOTOR_POWER_W, MOTOR_TORQUE_NM, PACK_J,
    REGEN_EFFICIENCY, WHEEL_RADIUS_M, ElectricActuation, ElectricConditions,
    ElectricVehicle, clamp,
)

__all__ = [
    "DRIVE_EFFICIENCY", "G", "GEAR_RATIO", "MOTOR_POWER_W", "MOTOR_TORQUE_NM", "PACK_J",
    "REGEN_EFFICIENCY", "WHEEL_RADIUS_M", "ElectricActuation", "ElectricConditions",
    "ElectricVehicle", "clamp",
]
