"""Drive the training vehicle from a local tablet-style console and capture demonstrations."""

import argparse
import io
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from threading import Lock, Thread
from time import monotonic, sleep

import numpy as np
from PIL import Image

from avlab.camera_rig import IMAGE_SHAPE, MODEL_Y_2025
from avlab.carla_env import CarlaEnv, DT
from avlab.electric_vehicle import ElectricConditions, clamp


PAGE = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>전기차 운전석</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111b24;color:#eef7fc;font:16px system-ui}
main{max-width:1050px;margin:auto;padding:clamp(12px,4vw,34px)}
h1,p{margin:.25em 0 1em} .scene{display:grid;grid-template-columns:2fr 1fr;gap:14px}
img{display:block;width:100%;aspect-ratio:5/3;object-fit:contain;background:#263440;border-radius:10px}
.panel{padding:16px;background:#213341;border-radius:10px} .speed{font:700 3rem system-ui;margin:0}
.data{margin:.9rem 0;color:#c6dce6;font-variant-numeric:tabular-nums}
.buttons{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
button{min-height:46px;padding:9px 14px;border:1px solid #547381;border-radius:8px;background:#2e4d5e;color:#fff;font:inherit;touch-action:none}
button:active,button[aria-pressed=true]{background:#9de6cc;color:#112f28}
@media(max-width:680px){.scene{grid-template-columns:1fr}.speed{font-size:2.1rem}}
</style>
<main><h1>전기차 운전석</h1><div class="scene"><img id="road" alt="학습 차량 전방 카메라">
<section class="panel" aria-label="차량 상태"><p class="speed"><span id="speed">0</span> <small>km/h</small></p>
<div id="drive" class="data"></div><div id="power" class="data"></div><div id="thermal" class="data"></div>
<output id="status" aria-live="polite"></output></section></div>
<div class="buttons" aria-label="운전 조작">
<button data-key="a">좌조향 A</button><button data-key="d">우조향 D</button>
<button data-key="w">엑셀 W</button><button data-key="s">브레이크 S</button>
</div><div class="buttons">
<button data-signal="left">좌측등</button><button data-signal="off">등 끄기</button><button data-signal="right">우측등</button>
<button id="hazard" aria-pressed="false">비상등</button><button id="record" aria-pressed="false">녹화</button>
<button id="restart">다시 시작</button></div>
<script>
const held=new Set();let signal="off",hazard=false,record=false,restart=0,lastFrame=-1;
const el=id=>document.getElementById(id);
addEventListener("keydown",e=>{const k=e.key.toLowerCase();if("wasd".includes(k)&&k.length===1){e.preventDefault();held.add(k)}});
addEventListener("keyup",e=>held.delete(e.key.toLowerCase()));
addEventListener("blur",()=>held.clear());
for(const button of document.querySelectorAll("[data-key]")){
 const key=button.dataset.key;
 button.onpointerdown=e=>{button.setPointerCapture(e.pointerId);held.add(key)};
 button.onpointerup=button.onpointercancel=button.onlostpointercapture=()=>held.delete(key);
}
for(const button of document.querySelectorAll("[data-signal]"))button.onclick=()=>{signal=button.dataset.signal;hazard=false;el("hazard").ariaPressed="false"};
el("hazard").onclick=()=>{hazard=!hazard;el("hazard").ariaPressed=String(hazard)};
el("record").onclick=()=>{record=!record;el("record").ariaPressed=String(record)};
el("restart").onclick=()=>restart++;
async function update(){
 try{
  await fetch("/control",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
   steer:.65*(Number(held.has("d"))-Number(held.has("a"))),throttle:Number(held.has("w")),brake:Number(held.has("s")),signal,hazard,record,restart})});
  const r=await(await fetch("/state",{cache:"no-store"})).json();
  if(r.frame!==undefined&&r.frame!==lastFrame){lastFrame=r.frame;el("road").src="/frame.jpg?t="+r.frame}
  if(r.speed_mps!==undefined){
   const n=(val,d=1)=>Number(val??0).toFixed(d);
   el("speed").textContent=n(r.speed_mps*3.6,0);
   el("drive").textContent=`조향 ${n(r.steering_angle_deg)}° · 엑셀 ${n(r.accelerator*100,0)}% · 브레이크 ${n(r.friction_brake*100,0)}%`;
   el("power").textContent=`배터리 ${n(r.battery_soc*100,0)}% · 모터 ${n(r.traction_kw)} kW · 회생 ${n(r.regeneration_kw)} kW`;
   el("thermal").textContent=`노면 ${n(r.road_temp_c)}° · 타이어 ${n(r.tire_temp_c)}° · 브레이크 ${n(r.brake_temp_c)}° · 실내 ${n(r.cabin_temp_c)}°`;
  }
  if(r.finished)el("status").textContent="주행 종료 · 다시 시작 버튼을 눌러 주세요.";
  else el("status").textContent=(r.recording?"모방학습 녹화 중":"주행 가능")+(r.brake_light?" · 정지등":"")+(r.left_light?" · 좌측등":"")+(r.right_light?" · 우측등":"");
 } catch {el("status").textContent="시뮬레이터 연결을 확인하는 중";}
 setTimeout(update,130);
}
update();
</script></main></html>"""


def decode_command(payload):
    action = [float(payload[key]) for key in ("steer", "throttle", "brake")]
    if not all(isfinite(value) for value in action) or payload.get("signal") not in ("off", "left", "right"):
        raise ValueError("Invalid control.")
    return {"action": [clamp(action[0], -.75, .75), clamp(action[1], 0, 1), clamp(action[2], 0, 1)],
            "signal": payload["signal"], "hazard": bool(payload.get("hazard")), "record": bool(payload.get("record")),
            "restart": int(payload.get("restart", 0))}


class PilotState:
    def __init__(self):
        self.lock = Lock()
        self.input = {"action": [0., 0., 1.], "signal": "off", "hazard": False, "record": False, "restart": 0}
        self.last_input = -1e9
        self.picture = None
        self.telemetry = {}

    def control(self):
        with self.lock:
            command = self.input.copy()
            if monotonic() - self.last_input > .65:
                command["action"] = [0., 0., 1.]
                command["record"] = False
            return command

    def publish(self, telemetry, frame=None):
        with self.lock:
            self.telemetry = telemetry
            if frame is not None:
                self.picture = frame


class Demonstrations:
    """Keep tick-level actions and index the synchronized surround images."""

    PHYSICS_FIELDS = ("battery_soc", "battery_temp_c", "battery_kw", "ambient_temp_c", "road_temp_c",
                      "tire_temp_c", "brake_temp_c", "tire_grip_factor", "brake_efficiency",
                      "cabin_temp_c", "hvac_kw", "motor_torque_nm")

    def __init__(self, folder, cameras):
        self.folder, self.cameras = folder, cameras
        self.next_number = 0
        self.reset()

    def reset(self):
        self.actions, self.nav, self.angle, self.regen, self.frames = [], [], [], [], []
        self.rgb, self.ticks, self.physics, self.speed = [], [], [], []

    def record(self, sim, obs, action, frame, same_frame):
        if same_frame:
            self.ticks.append(len(self.actions))
            self.rgb.append(obs["camera"].copy())
        self.nav.append(obs["nav"].copy())
        self.actions.append(action.copy())
        self.angle.append(sim.front_wheel_angle_deg())
        self.regen.append(sim.regenerative_decel_mps2)
        self.frames.append(frame)
        self.speed.append(sim.state["speed"])
        telemetry = sim.electric_vehicle.telemetry()
        self.physics.append([telemetry[field] for field in self.PHYSICS_FIELDS])
        if len(self.actions) >= 80:
            self.save()

    def save(self):
        if not self.actions:
            return
        file = self.folder / f"demonstration-{self.next_number:05d}.npz"
        temporary = file.with_suffix(".pending")
        rgb = np.stack(self.rgb) if self.rgb else np.empty((0, len(self.cameras), *IMAGE_SHAPE), dtype=np.uint8)
        nav = np.stack(self.nav)
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, rgb=rgb, ticks=np.asarray(self.ticks, dtype=np.int64), nav=nav,
                speed=nav[:, 0], measured_speed_mps=self.speed, steering_angle_deg=self.angle,
                electric_state=np.asarray(self.physics),
                electric_state_fields=self.PHYSICS_FIELDS,
                regenerative_decel_mps2=self.regen, simulated_frame=self.frames, camera_names=self.cameras,
                demonstrated_actions=np.stack(self.actions), dt_s=DT)
        temporary.replace(file)
        self.next_number += 1
        self.reset()


def handler_for(state):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self.respond(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/state":
                with state.lock:
                    body = json.dumps(state.telemetry).encode()
                self.respond(200, body, "application/json")
            elif path == "/frame.jpg":
                with state.lock:
                    body = state.picture
                self.respond(200 if body else 204, body or b"", "image/jpeg")
            else:
                self.respond(404, b"", "text/plain")

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.path != "/control" or not 0 < size <= 2048:
                    raise ValueError
                command = decode_command(json.loads(self.rfile.read(size)))
            except (KeyError, TypeError, ValueError):
                self.respond(400, b"", "text/plain")
                return
            with state.lock:
                state.input = command
                state.last_input = monotonic()
            self.respond(204, b"", "text/plain")

        def log_message(self, fmt, *args):
            pass

    return Handler


def drive(sim, pilot, record):
    observation, _ = sim.reset(seed=3025)
    frame, image_frame = sim.camera_frame_id, None
    restart, finished = 0, False
    display = {}
    try:
        while True:
            began = monotonic()
            command = pilot.control()
            if command["restart"] != restart:
                record.save()
                observation, _ = sim.reset()
                frame, restart, finished = sim.camera_frame_id, command["restart"], False
                display = {}
            image = None
            if image_frame != sim.camera_frame_id:
                image_frame = sim.camera_frame_id
                stream = io.BytesIO()
                Image.fromarray(observation["camera"][0]).save(stream, format="JPEG", quality=83)
                image = stream.getvalue()
            if not finished:
                sim.set_vehicle_indicators(command["signal"], hazard=command["hazard"])
                action = np.asarray(command["action"], dtype=np.float32)
                if command["record"]:
                    record.record(sim, observation, action, frame, sim.camera_frame_id == frame)
                elif record.actions:
                    record.save()
                observation, _, terminated, truncated, info = sim.step(action)
                frame = info["frame"]
                display = info["electric_vehicle"]
                finished = terminated or truncated
                if finished:
                    record.save()
            pilot.publish(display | {"frame": image_frame, "recording": command["record"] and not finished,
                                     "finished": finished}, image)
            sleep(max(0, DT - (monotonic() - began)))
    except KeyboardInterrupt:
        pass
    finally:
        record.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--carla-port", type=int, default=2000)
    parser.add_argument("--console-port", type=int, default=8765)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--ambient-c", type=float, default=20.)
    parser.add_argument("--road-c", type=float, default=24.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = CarlaEnv(args.town, "lane", port=args.carla_port, camera=True, camera_rig=MODEL_Y_2025,
                   camera_every=4, horizon=2400, longitudinal_control="pedals",
                   electric_conditions=ElectricConditions(ambient_c=args.ambient_c, road_c=args.road_c))
    pilot = PilotState()
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.console_port), handler_for(pilot)) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            print(f"Manual driving console at http://127.0.0.1:{args.console_port}", flush=True)
            drive(env, pilot, Demonstrations(args.output, env.policy_cameras))
    finally:
        env.close()


if __name__ == "__main__":
    main()
