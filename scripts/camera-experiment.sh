#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${AV_RUNTIME_DIR:-"$repo/.runtime"}
python="$runtime/lab-venv/bin/python"
port=${AV_CARLA_PORT:-2000}
town=${AV_TRAIN_TOWN:-Town04}
test_town=${AV_TEST_TOWN:-Town05}
run=${1:-"$repo/runs/camera-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p -- "$(dirname -- "$run")"
mkdir -- "$run"
run=$(cd -- "$run" && pwd)

# Run against a dedicated CARLA instance started with -RenderOffScreen.
train_episodes=${AV_TRAIN_EPISODES:-35}
val_episodes=${AV_VAL_EPISODES:-12}
test_episodes=${AV_TEST_EPISODES:-20}
horizon=${AV_CAMERA_HORIZON:-600}
train_scenario=${AV_TRAIN_SCENARIO:-mixed}
read -r -a scenarios <<< "${AV_EVAL_SCENARIOS:-lane lead stop pedestrian obstacle}"
checkpoints=${AV_CAMERA_CHECKPOINTS:-"$run"}
if [[ -z ${AV_CAMERA_CHECKPOINTS:-} ]]; then
    common_train=(--port "$port" --town "$town" --scenario "$train_scenario" --horizon "$horizon" --randomize)
    "$python" -m avlab.carla_lab collect "${common_train[@]}" \
        --episodes "$train_episodes" --seed 1000 --output "$run/train"
    "$python" -m avlab.carla_lab collect "${common_train[@]}" \
        --episodes "$val_episodes" --seed 1100 --output "$run/validation"
    "$python" -m avlab.carla_lab train-camera --device cuda --epochs "${AV_BC_EPOCHS:-10}" \
        --train "$run/train" --validation "$run/validation" --output "$run/bc"
    "$python" -m avlab.carla_lab train-ppo "${common_train[@]}" --device cuda \
        --camera-model "$run/bc/camera.pt" --steps "${AV_PPO_STEPS:-10240}" \
        --rollout-steps "${AV_PPO_ROLLOUT_STEPS:-1024}" --seed 1200 --output "$run/ppo"
fi
test -f "$checkpoints/bc/camera.pt"
test -f "$checkpoints/ppo/ppo.zip"
for scenario in "${scenarios[@]}"; do
    test_args=(--port "$port" --town "$test_town" --scenario "$scenario" --episodes "$test_episodes" \
               --horizon "$horizon" --seed 2000)
    recording=()
    if [[ ${AV_RECORD_EVAL:-0} == 1 ]]; then recording=(--video); fi
    camera_args=(--camera-model "$checkpoints/bc/camera.pt" --device cuda)
    "$python" -m avlab.carla_lab eval "${test_args[@]}" "${camera_args[@]}" "${recording[@]}" \
        --mode camera --output "$run/bc-$scenario"
    "$python" -m avlab.carla_lab eval "${test_args[@]}" "${camera_args[@]}" "${recording[@]}" \
        --mode residual --model "$checkpoints/ppo/ppo.zip" --output "$run/ppo-$scenario"
    if [[ ${AV_EVAL_TEACHER:-0} == 1 ]]; then
        "$python" -m avlab.carla_lab eval "${test_args[@]}" --mode teacher --rgb \
            --output "$run/teacher-$scenario"
    fi
done
