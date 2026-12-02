#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${AV_RUNTIME_DIR:-"$repo/.runtime"}
port=${AV_CARLA_PORT:-2000}
run=${1:?Provide a result directory}
pid=''
cleanup() {
    if [[ -n "$pid" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=''
    fi
}
mkdir -- "$run"
run=$(cd -- "$run" && pwd)
export AV_CARLA_CACHE="$runtime/carla-cache"
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_server() {
    local log=$1
    local town=${2:-}
    local map=()
    if [[ -n "$town" ]]; then map=("/Game/Carla/Maps/$town"); fi
    ulimit -c 0
    setsid "$runtime/carla-0.9.15/CarlaUE4.sh" "${map[@]}" -RenderOffScreen -quality-level=Low -nosound \
        -unattended -NoSplash -ResX=320 -ResY=180 -stdout -FullStdOutLogOutput \
        "-carla-rpc-port=$port" > "$log" 2>&1 &
    pid=$!
    "$runtime/lab-venv/bin/python" "$repo/scripts/wait-carla.py" "$port" "$pid" "${AV_CARLA_START_TIMEOUT:-150}"
}

if [[ ${AV_CAMERA_WORLD:-0} == 1 ]]; then
    mkdir -- "$run/experiment"
    if [[ -z ${AV_WORLD_CHECKPOINT:-} ]]; then
        start_server "$run/carla-train.log" "${AV_TRAIN_TOWN:-Town04}"
        bash "$repo/scripts/camera-world-experiment.sh" train "$run/experiment"
        cleanup
        AV_WORLD_CHECKPOINT="$run/experiment/world/world-policy.pt"
    fi
    test -r "$AV_WORLD_CHECKPOINT"
    start_server "$run/carla-eval.log" "${AV_TEST_TOWN:-Town05}"
    AV_WORLD_CHECKPOINT="$AV_WORLD_CHECKPOINT" \
        bash "$repo/scripts/camera-world-experiment.sh" eval "$run/experiment"
else
    start_server "$run/carla.log"
    bash "$repo/scripts/camera-experiment.sh" "$run/experiment"
fi
