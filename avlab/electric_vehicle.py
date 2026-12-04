"""Reduced-order electric drivetrain, cabin and brake temperatures for simulation."""

from dataclasses import dataclass
from math import isfinite


G = 9.81
PACK_J = 75.0 * 3_600_000
MOTOR_TORQUE_NM = 300.0
MOTOR_POWER_W = 165_000.0
GEAR_RATIO = 9.1
WHEEL_RADIUS_M = .345
DRIVE_EFFICIENCY = .90
REGEN_EFFICIENCY = .82


def clamp(value, lo, hi):
    return min(hi, max(lo, value))


@dataclass(frozen=True)
class ElectricConditions:
    ambient_c: float = 20.0
    road_c: float = 24.0
    initial_soc: float = .70
    cabin_target_c: float | None = 22.0
    initial_battery_c: float | None = None
    initial_tire_c: float | None = None
    initial_brake_c: float | None = None

    def __post_init__(self):
        values = (self.ambient_c, self.road_c, self.initial_soc, self.cabin_target_c,
                  self.initial_battery_c, self.initial_tire_c, self.initial_brake_c)
        if any(value is not None and not isfinite(value) for value in values):
            raise ValueError("Vehicle environment inputs must be finite.")
        if not 0 <= self.initial_soc <= 1:
            raise ValueError("Initial battery charge must be between zero and one.")


@dataclass(frozen=True)
class ElectricActuation:
    drive_force_n: float
    friction_decel_mps2: float
    regenerative_decel_mps2: float
    left_light: bool
    right_light: bool
    brake_light: bool


class ElectricVehicle:
    """One state per CARLA ego, with a representative tire and disc axle pair."""

    def __init__(self, mass_kg, conditions):
        if not isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("The vehicle requires a positive finite mass.")
        self.mass_kg = mass_kg
        self.ambient_c = conditions.ambient_c
        self.road_c = conditions.road_c
        self.energy_j = PACK_J * conditions.initial_soc
        self.battery_c = self.ambient_c if conditions.initial_battery_c is None else conditions.initial_battery_c
        self.tire_c = (self.ambient_c + self.road_c) / 2 if conditions.initial_tire_c is None else conditions.initial_tire_c
        self.brake_c = self.ambient_c if conditions.initial_brake_c is None else conditions.initial_brake_c
        self.cabin_c = self.ambient_c
        self.cabin_target_c = conditions.cabin_target_c
        self.signal = "off"
        self.hazard = False
        self.signal_time = 0.0
        self.drive_kw = self.regen_kw = self.hvac_kw = self.pack_kw = self.motor_torque_nm = 0.0

    @property
    def soc(self):
        return self.energy_j / PACK_J

    @property
    def tire_grip(self):
        # Modern road tires keep a broad operating range. This factor models
        # cold and overheated rubber, independently of brake disc fade.
        cold_loss = max(0.0, 44 - self.tire_c) * .004
        hot_loss = max(0.0, self.tire_c - 80) * .005
        return clamp(1.02 - cold_loss - hot_loss, .55, 1.02)

    @property
    def brake_efficiency(self):
        return clamp(1.0 - max(0.0, self.brake_c - 270.0) * .0016, .45, 1.0)

    def set_indicators(self, signal="off", *, hazard=False):
        if signal not in ("off", "left", "right"):
            raise ValueError("Signal must be off, left, or right.")
        if signal != self.signal or bool(hazard) != self.hazard:
            self.signal_time = 0.0
        self.signal, self.hazard = signal, bool(hazard)

    def step(self, pedals, speed_mps, dt):
        if not isfinite(speed_mps) or not 0 < dt <= .2:
            raise ValueError("Vehicle speed must be finite and the tick must be in (0, 0.2] seconds.")
        speed = abs(speed_mps)
        mass = self.mass_kg
        available_w = self.energy_j / dt
        battery_drive = min(clamp((self.battery_c + 22) / 28, .22, 1.0),
                            clamp((66 - self.battery_c) / 19, .18, 1.0))
        battery_charge = min(clamp((self.battery_c + 8) / 28, 0, 1),
                             clamp((58 - self.battery_c) / 18, 0, 1),
                             clamp((1 - self.soc) / .11, 0, 1))
        cabin_error = 0 if self.cabin_target_c is None else self.cabin_target_c - self.cabin_c
        heat_pump_cop = 2.5 if self.ambient_c > 0 else 1.4
        climate_w = clamp(abs(cabin_error) * 190., 0.0, 3_500.0)
        base_w = min(available_w, 350.)
        climate_w = min(climate_w, max(0.0, available_w - base_w))
        usable_drive_w = max(0.0, min(available_w - base_w - climate_w, 190_000 * battery_drive))

        motor_limit_n = MOTOR_TORQUE_NM * GEAR_RATIO / WHEEL_RADIUS_M
        motor_power_w = min(MOTOR_POWER_W, usable_drive_w * DRIVE_EFFICIENCY)
        drive_force_n = min(motor_limit_n, motor_power_w / max(speed, .6),
                            mass * G * self.tire_grip) * pedals.accelerator
        if usable_drive_w <= 0 or pedals.hand_brake:
            drive_force_n = 0.0
        drive_w = drive_force_n * speed / DRIVE_EFFICIENCY
        motion_limit = speed / dt
        grip_limit = G * self.tire_grip
        max_charge_w = min(70_000.0 * battery_charge, (PACK_J - self.energy_j) / dt)
        regen = min(pedals.regenerative_decel_mps2, motion_limit, grip_limit,
                    max_charge_w / (mass * max(speed, .05) * REGEN_EFFICIENCY))
        friction = min(9.0 * pedals.friction_brake * self.brake_efficiency,
                       max(0.0, min(grip_limit, motion_limit) - regen))
        regen_w = mass * regen * speed * REGEN_EFFICIENCY
        brake_w = mass * friction * speed
        self.energy_j = clamp(self.energy_j + dt * (regen_w - drive_w - climate_w - base_w), 0, PACK_J)
        self.drive_kw, self.regen_kw, self.hvac_kw = drive_w / 1_000, regen_w / 1_000, climate_w / 1_000
        self.pack_kw = (drive_w + climate_w + base_w - regen_w) / 1_000
        self.motor_torque_nm = (drive_force_n - mass * regen) * WHEEL_RADIUS_M / GEAR_RATIO

        thermal_cabin_w = (heat_pump_cop * climate_w if cabin_error > 0 else -2.4 * climate_w)
        self.cabin_c += dt * ((self.ambient_c - self.cabin_c) * 115. + thermal_cabin_w) / 48_000.
        pack_heat_w = (self.pack_kw * 1_000 / 360.) ** 2 * .062
        self.battery_c += dt * (pack_heat_w + (self.ambient_c - self.battery_c) * 90.) / 310_000.
        disc_to_tire_w = (self.brake_c - self.tire_c) * 14.
        rolling_heat_w = .012 * mass * G * speed
        self.tire_c += dt * (rolling_heat_w * .72 + disc_to_tire_w +
            (self.road_c - self.tire_c) * 32. + (self.ambient_c - self.tire_c) * (30. + 2.1 * speed)) / 52_000.
        self.brake_c += dt * (.92 * brake_w - disc_to_tire_w +
            (self.ambient_c - self.brake_c) * (26. + 3.2 * speed)) / 9_000.

        flashing = int(self.signal_time / .5) % 2 == 0
        self.signal_time += dt
        return ElectricActuation(drive_force_n, friction, regen,
                                 flashing and (self.hazard or self.signal == "left"),
                                 flashing and (self.hazard or self.signal == "right"),
                                 pedals.friction_brake > .04 or regen >= .38)

    def telemetry(self):
        return {"battery_soc": self.soc, "battery_temp_c": self.battery_c, "battery_kw": self.pack_kw,
                "ambient_temp_c": self.ambient_c, "road_temp_c": self.road_c, "tire_temp_c": self.tire_c,
                "brake_temp_c": self.brake_c, "tire_grip_factor": self.tire_grip,
                "brake_efficiency": self.brake_efficiency, "cabin_temp_c": self.cabin_c,
                "cabin_target_c": self.cabin_target_c, "hvac_kw": self.hvac_kw,
                "traction_kw": self.drive_kw, "regeneration_kw": self.regen_kw,
                "motor_torque_nm": self.motor_torque_nm, "signal": self.signal, "hazard": self.hazard}
