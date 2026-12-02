#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ( $1 != probe && $1 != run && $1 != camera ) ]]; then
    printf 'Usage: %s {probe|run|camera} /path/to/runpod-network-volume\n' "$0" >&2
    exit 2
fi

mode=$1
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
volume=$(cd -- "$2" && pwd -P)
if ! mountpoint -q -- "$volume"; then
    printf 'Runpod results path must be a mounted volume: %s\n' "$volume" >&2
    exit 2
fi

results="$volume/avlab-runs"
mkdir -p -- "$results"
run=$(mktemp -d "$results/$mode-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Run directory: %s\n' "$run"

status=0
if [[ $mode == probe ]]; then
    printf 'AVLAB Runpod transfer probe\n' > "$run/probe.txt"
else
    export AV_RUNTIME_DIR="${AV_RUNTIME_DIR:-/tmp/avlab-runtime-$UID}"
    export AV_GPU_WORKLOAD=lead
    experiment=run-lead.sh
    if [[ $mode == camera ]]; then
        export AV_GPU_WORKLOAD=camera
        experiment=run-camera.sh
        if [[ ${AV_CAMERA_WORLD:-0} == 1 ]]; then
            export AV_CAMERA_DATASET_DIR="${AV_CAMERA_DATASET_DIR:-"$volume/avlab-datasets/${run##*/}"}"
        fi
    fi
    if "$repo/scripts/gpu-bootstrap.sh" 2>&1 | tee "$run/bootstrap.log"; then
        if "$repo/scripts/$experiment" "$run/$AV_GPU_WORKLOAD" 2>&1 | tee "$run/evaluation.log"; then
            :
        else
            status=$?
            if [[ $mode == camera && -n ${AV_CAMERA_CHECKPOINTS:-${AV_WORLD_CHECKPOINT:-}} && -n ${AV_EVAL_FALLBACK_TOWN:-} ]]; then
                printf 'Initial evaluation failed. Starting a fresh CARLA process for %s.\n' "$AV_EVAL_FALLBACK_TOWN"
                status=0
                AV_TEST_TOWN="$AV_EVAL_FALLBACK_TOWN" "$repo/scripts/$experiment" "$run/camera-fallback" \
                    2>&1 | tee "$run/fallback.log" || status=$?
            fi
        fi
    else
        status=$?
    fi
fi

printf '%s\n' "$status" > "$run/exit_status"
archive="${run##*/}.tgz"
cd -- "$results"
tar -czf "$archive.partial" -C "$run" .
mv -- "$archive.partial" "$archive"
sha256sum -- "$archive" > "$archive.sha256.partial"
mv -- "$archive.sha256.partial" "$archive.sha256"
printf 'Result archive: %s/%s\n' "$results" "$archive"
exit "$status"
