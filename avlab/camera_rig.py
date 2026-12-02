from dataclasses import dataclass


IMAGE_SHAPE = (96, 160, 3)
DEPTH_STRIDE = 2
MAX_DEPTH_METERS = 60.0
SINGLE_CAMERA = "single"
MODEL_Y_2025 = "model-y-2025"


@dataclass(frozen=True)
class CameraMount:
    name: str
    x: float
    y: float
    z: float
    pitch: float
    yaw: float
    fov: float
    exterior: bool = True


# CARLA vehicle coordinates in meters (X forward, Y right, Z up), angles in degrees.
# Model Y Juniper mounting zones are approximated on CARLA's Tesla Model 3 mesh.
CAMERA_RIGS = {
    SINGLE_CAMERA: (
        CameraMount("front", 1.4, 0.0, 1.4, pitch=0, yaw=0, fov=90),
    ),
    MODEL_Y_2025: (
        CameraMount("front_wide", 0.72, 0.04, 1.45, pitch=-4, yaw=0, fov=120),
        CameraMount("front_main", 0.72, -0.04, 1.45, pitch=-2, yaw=0, fov=75),
        CameraMount("front_bumper", 2.43, 0.0, 0.58, pitch=-19, yaw=0, fov=135),
        CameraMount("left_fender", 1.12, -0.98, 0.82, pitch=-6, yaw=-122, fov=115),
        CameraMount("right_fender", 1.12, 0.98, 0.82, pitch=-6, yaw=122, fov=115),
        CameraMount("left_pillar", -0.32, -0.89, 1.26, pitch=-5, yaw=-55, fov=120),
        CameraMount("right_pillar", -0.32, 0.89, 1.26, pitch=-5, yaw=55, fov=120),
        CameraMount("rear", -2.42, 0.0, 0.85, pitch=-14, yaw=180, fov=130),
        CameraMount("cabin", 0.63, 0.0, 1.29, pitch=-19, yaw=180, fov=100, exterior=False),
    ),
}


def policy_camera_names(rig):
    return tuple(mount.name for mount in CAMERA_RIGS[rig] if mount.exterior)


def configure_fixed_exposure(blueprint):
    """Use a fixed daylight exposure for CARLA repeatability experiments."""
    for name, value in (("exposure_mode", "manual"), ("iso", "100"), ("shutter_speed", "200"), ("fstop", "5.6")):
        if not blueprint.has_attribute(name):
            raise ValueError(f"The RGB camera does not support {name}.")
        blueprint.set_attribute(name, value)
