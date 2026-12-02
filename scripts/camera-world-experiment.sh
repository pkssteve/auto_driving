#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${AV_RUNTIME_DIR:-"$repo/.runtime"}
python="$runtime/lab-venv/bin/python"
phase=${1:?Provide train or eval}
run=${2:?Provide a result directory}
dataset=${AV_CAMERA_DATASET_DIR:-"$run/dataset"}
baseline=${AV_CAMERA_BASELINE:-}

rig=model-y-2025
device=${AV_CAMERA_DEVICE:-cuda}
train_town=${AV_TRAIN_TOWN:-Town04}
test_town=${AV_TEST_TOWN:-Town05}
scenario_list=(lane lead stop pedestrian obstacle)
common=(--port "${AV_CARLA_PORT:-2000}" --horizon "${AV_CAMERA_HORIZON:-750}"
        --longitudinal-control "${AV_LONGITUDINAL_CONTROL:-legacy}")
camera_every=${AV_CAMERA_RECORD_EVERY:-5}

if [[ $phase == train ]]; then
    mkdir -p -- "$(dirname -- "$dataset")"
    mkdir -- "$dataset"
    mkdir -- "$run/collection" "$dataset/train" "$dataset/validation"
    for split in validation train; do
        if [[ $split == validation ]]; then
            episodes=${AV_VAL_EPISODES:-1}
            start_seed=4000
        else
            episodes=${AV_TRAIN_EPISODES:-2}
            start_seed=3000
        fi
        for i in "${!scenario_list[@]}"; do
            scenario=${scenario_list[$i]}
            destination="$dataset/$split/$scenario"
            "$python" -m avlab.carla_lab collect "${common[@]}" --town "$train_town" --randomize \
                --camera-rig "$rig" --depth-supervision \
                --scenario "$scenario" --episodes "$episodes" --seed "$((start_seed + i * 100))" \
                --camera-every "$camera_every" --record-every "$camera_every" --output "$destination"
            mkdir -- "$run/collection/$split-$scenario"
            cp -- "$destination"/{report.json,camera-rig.json,cameras.png} "$run/collection/$split-$scenario/"
        done
    done
    "$python" -m avlab.carla_lab train-world --device "$device" \
        --train "$dataset/train" --validation "$dataset/validation" --output "$run/world" \
        --depth-epochs "${AV_DEPTH_EPOCHS:-5}" --policy-epochs "${AV_WORLD_POLICY_EPOCHS:-10}"
    exit
fi
if [[ $phase != eval ]]; then printf 'Expected train or eval, got %s\n' "$phase" >&2; exit 2; fi
checkpoint=${AV_WORLD_CHECKPOINT:?Provide the trained world-policy.pt}
test -r "$checkpoint"
if [[ -n "$baseline" ]]; then test -r "$baseline"; fi
hazard_args=()
if [[ -n ${AV_WORLD_HAZARD_MODEL:-} ]]; then
    hazard_args=(--hazard-model "$AV_WORLD_HAZARD_MODEL")
fi

for i in "${!scenario_list[@]}"; do
    scenario=${scenario_list[$i]}
    evaluation=("${common[@]}" --town "$test_town" --scenario "$scenario" \
                --seed "$((5000 + i * 100))" --episodes "${AV_TEST_EPISODES:-2}")
    "$python" -m avlab.carla_lab eval "${evaluation[@]}" --mode world --device "$device" --video \
        --camera-every "$camera_every" --world-steering "${AV_WORLD_STEERING:-learned}" \
        "${hazard_args[@]}" \
        --world-model "$checkpoint" --output "$run/world-$scenario"
    "$python" -m avlab.carla_lab eval "${evaluation[@]}" --mode teacher --camera-rig "$rig" --rgb \
        --camera-every "$camera_every" \
        --output "$run/teacher-$scenario"
    if [[ -n "$baseline" ]]; then
        "$python" -m avlab.carla_lab eval "${evaluation[@]}" --mode camera --device "$device" \
            --camera-model "$baseline" --output "$run/baseline-$scenario"
    fi
done
