#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${AV_RUNTIME_DIR:-"$repo/.runtime"}
port=${AV_CARLA_PORT:-2000}
traffic_port=${AV_TRAFFIC_PORT:-28000}
route=${AV_BENCH_ROUTE:-23687}
limit=${AV_LEAD_TIME_LIMIT:-90m}
startup_timeout=${AV_CARLA_START_TIMEOUT:-150}
if [[ ! $startup_timeout =~ ^[1-9][0-9]*$ ]]; then
    echo 'AV_CARLA_START_TIMEOUT must be a positive number of seconds.' >&2
    exit 2
fi
run=${1:-"$repo/runs/lead-$(date -u +%Y%m%dT%H%M%SZ)"}
runtime=$(cd -- "$runtime" && pwd)
lead="$runtime/lead"
weights="$runtime/visiononly_resnet34_v1.5.1/seed0"
python="$runtime/lead-venv/bin/python"
carla="$runtime/carla-0.9.15/CarlaUE4.sh"
route_xml="$lead/src/lead/routes/benchmark_routes/bench2drive/$route.xml"
test -x "$python" && test -x "$carla" && test -f "$route_xml"
mkdir -p -- "$(dirname -- "$run")"
mkdir -- "$run"
run=$(cd -- "$run" && pwd)
"$python" - "$port" "$traffic_port" <<'PY'
import socket
import sys

for port in set([int(sys.argv[1]), int(sys.argv[1]) + 1, int(sys.argv[2])]):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
PY
printf 'route=%s\nlead_revision=%s\nweights_sha256=%s\ncarla_host=127.0.0.1\n' "$route" \
    "$(git -C "$lead" rev-parse HEAD)" "$(sha256sum "$weights/model_0030.pth" | cut -d' ' -f1)" >"$run/manifest.txt"

# LEAD v1.5.1 does not forward --host. Use IPv4 for its local Bench2Drive client.
"$python" - "$lead/3rd_party/leaderboard/bench2drive/leaderboard/leaderboard/leaderboard_evaluator.py" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()
original = "'--host', default='localhost',"
updated = "'--host', default='127.0.0.1',"
if source.count(original) == 1:
    path.write_text(source.replace(original, updated, 1))
elif source.count(updated) != 1:
    sys.exit("The pinned Bench2Drive evaluator host setting was not found.")
PY

setsid "$carla" -RenderOffScreen -quality-level=Low -nosound -unattended -NoSplash \
    -stdout -FullStdOutLogOutput "-abslog=$run/carla-engine.log" "-carla-rpc-port=$port" \
    >"$run/carla.log" 2>&1 &
sim_pid=$!
cleanup() {
    kill -TERM -- "-$sim_pid" 2>/dev/null || true
    wait "$sim_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$python" "$repo/scripts/wait-carla.py" "$port" "$sim_pid" "$startup_timeout"
cd -- "$lead"
export WANDB_MODE=offline
export LEAD_CONFIG='evaluation.produce_demo_video=true evaluation.produce_input_video=true'
timeout --kill-after=30s "$limit" "$python" -m lead --bench2drive \
    --checkpoint "$weights" --routes "$route_xml" --port "$port" \
    --traffic-manager-port "$traffic_port" --output-dir "$run/evaluation" 2>&1 | tee "$run/evaluation.log"
"$python" - "$run/evaluation" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
path = root / "checkpoint_endpoint.json"
payload = json.loads(path.read_text())
records = payload.get("_checkpoint", {}).get("records", [])
if not records:
    sys.exit(f"Evaluator did not record a route in {path}.")
videos = [str(p) for p in root.rglob("*.mp4") if p.stat().st_size]
print("Route status:", [row.get("status") for row in records])
if not videos:
    sys.exit(f"No driving video was generated. See {path} and evaluation.log.")
print("Videos:", "\n".join(videos))
PY
