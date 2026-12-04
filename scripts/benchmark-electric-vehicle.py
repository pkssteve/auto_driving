"""Exercise EV heating, brake fade, power flow and indicator cycles."""

import argparse
import json
from pathlib import Path

from avlab.electric_vehicle import ElectricConditions, ElectricVehicle
from avlab.longitudinal import blend_pedals


DT = .05


def no_braking(plant, speed, seconds, accelerator=0):
    for _ in range(round(seconds / DT)):
        pedals = blend_pedals(accelerator, 0, speed, regenerative=False)
        plant.step(pedals, speed, DT)
    return plant.telemetry()


def stop(conditions, starting_speed=23.0):
    plant = ElectricVehicle(1900, conditions)
    speed, distance, elapsed = starting_speed, 0., 0.
    initial, rows = None, []
    while speed > .01 and elapsed < 25:
        step = plant.step(blend_pedals(0, 1, speed, regenerative=True), speed, DT)
        decel = step.friction_decel_mps2 + step.regenerative_decel_mps2
        if initial is None:
            initial = decel
        next_speed = max(0., speed - decel * DT)
        distance += (speed + next_speed) / 2 * DT
        rows.append(plant.telemetry() | {"simulation_s": elapsed, "speed_mps": next_speed,
                                        "accelerator": 0, "friction_brake": 1, "steering_angle_deg": 0,
                                        "regenerative_decel_mps2": step.regenerative_decel_mps2,
                                        "friction_decel_mps2": step.friction_decel_mps2,
                                        "brake_light": step.brake_light, "left_light": step.left_light,
                                        "right_light": step.right_light})
        speed, elapsed = next_speed, elapsed + DT
    assert speed < .01 and initial is not None
    return {"initial_decel_mps2": initial, "distance_m": distance, "elapsed_s": elapsed,
            "final_brake_temp_c": plant.brake_c}, rows


def run():
    cold, cold_rows = stop(ElectricConditions(ambient_c=-4, road_c=-2, initial_tire_c=0))
    warm, warm_rows = stop(ElectricConditions(initial_tire_c=45, initial_brake_c=70))
    hot, hot_rows = stop(ElectricConditions(ambient_c=38, road_c=55, initial_tire_c=112, initial_brake_c=530))
    assert warm["distance_m"] < cold["distance_m"] < hot["distance_m"]
    calm = no_braking(ElectricVehicle(1900, ElectricConditions(road_c=55, initial_tire_c=25)), 0, 180)
    fast = no_braking(ElectricVehicle(1900, ElectricConditions(road_c=55, initial_tire_c=25)), 28, 180)
    assert fast["tire_temp_c"] > calm["tire_temp_c"] > 25
    loaded = no_braking(ElectricVehicle(1900, ElectricConditions()), 23, 60, .6)
    assert loaded["battery_temp_c"] > 20 and loaded["battery_soc"] < .7
    cold_air = no_braking(ElectricVehicle(1900, ElectricConditions(ambient_c=0)), 0, 180)
    hot_air = no_braking(ElectricVehicle(1900, ElectricConditions(ambient_c=37)), 0, 180)
    assert cold_air["cabin_temp_c"] > 0 and hot_air["cabin_temp_c"] < 37
    medium = ElectricVehicle(1900, ElectricConditions())
    full = ElectricVehicle(1900, ElectricConditions(initial_soc=1.0))
    pedals = blend_pedals(0, 0, 16, regenerative=True)
    first, second = medium.step(pedals, 16, DT), full.step(pedals, 16, DT)
    assert first.regenerative_decel_mps2 > 0 and second.regenerative_decel_mps2 == 0
    assert first.brake_light and not second.brake_light
    medium.set_indicators("left")
    indicator = medium.step(pedals, 16, DT)
    assert indicator.left_light and not indicator.right_light
    medium.set_indicators("right")
    indicator = medium.step(pedals, 16, DT)
    assert indicator.right_light and not indicator.left_light
    medium.set_indicators(hazard=True)
    states = [medium.step(pedals, 16, DT) for _ in range(24)]
    assert all(p.left_light == p.right_light for p in states)
    assert any(p.left_light for p in states) and any(not p.left_light for p in states)
    return {"braking": {"cold": cold, "warm": warm, "overheated": hot},
            "tire_temperature_c": {"parked": calm["tire_temp_c"], "at_28_mps": fast["tire_temp_c"]},
            "battery_after_60s": {"temperature_c": loaded["battery_temp_c"], "soc": loaded["battery_soc"]},
            "cabin_after_180s": {"heating": cold_air["cabin_temp_c"], "cooling": hot_air["cabin_temp_c"]},
            "regen_mps2": {"battery_70_percent": first.regenerative_decel_mps2,
                           "battery_full": second.regenerative_decel_mps2}, "indicator_cycles_checked": True
            }, {"cold": cold_rows, "warm": warm_rows, "overheated": hot_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checks, frames = run()
    (args.output / "electric-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (args.output / "electric-telemetry.json").write_text(json.dumps(frames, separators=(",", ":")) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
