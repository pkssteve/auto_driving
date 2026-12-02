#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${AV_RUNTIME_DIR:-"$repo/.runtime"}
lead_commit=3764f79698922896638638df8062f2e064034610
weights_revision=0a7a540df6a9dff6e0f3a64eb03222216b3f430c

if (( EUID == 0 )); then
    echo "Run this as the non-root user that will run Unreal Engine." >&2
    exit 1
fi
for command in nvidia-smi vulkaninfo uv ffmpeg curl git flock sha256sum; do
    command -v "$command" >/dev/null || { echo "Missing GPU host dependency: $command" >&2; exit 1; }
done
mkdir -p "$runtime"
runtime=$(cd -- "$runtime" && pwd)
exec 9>"$runtime/bootstrap.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
vulkaninfo --summary >"$runtime/vulkan.txt"
if ! grep -Eqi 'deviceName.*NVIDIA' "$runtime/vulkan.txt"; then
    echo "NVIDIA Vulkan device not visible. Verify the graphics-capable driver/container." >&2
    exit 1
fi

export UV_CACHE_DIR="$runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_LINK_MODE=copy
fetch() {
    local url=$1 path=$2 expected_size=$3
    if [ -f "$path" ] && [ "$(stat -c %s "$path")" = "$expected_size" ]; then
        return
    fi
    curl --fail --location --retry 3 --continue-at - --output "$path.part" "$url"
    [ "$(stat -c %s "$path.part")" = "$expected_size" ]
    mv -- "$path.part" "$path"
}
bucket=https://carla-releases.s3.us-east-005.backblazeb2.com/Linux
carla_root="$runtime/carla-0.9.15"
mkdir -p "$carla_root"
if [ ! -f "$carla_root/.base-ready" ]; then
    archive="$runtime/CARLA_0.9.15.tar.gz"
    fetch "$bucket/CARLA_0.9.15.tar.gz" "$archive" 8386636048
    tar -xzf "$archive" --no-same-owner -C "$carla_root"
    test -x "$carla_root/CarlaUE4.sh"
    touch "$carla_root/.base-ready"
    rm -- "$archive"
fi
if [ "${AV_GPU_WORKLOAD:-lead}" = camera ]; then
    uv venv "$runtime/lab-venv" --python 3.10
    uv pip install --python "$runtime/lab-venv/bin/python" --torch-backend=cu128 \
        'torch==2.8' -e "$repo[carla]"
    "$runtime/lab-venv/bin/python" -c 'import carla, torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
    printf 'Camera GPU setup ready in %s\n' "$runtime"
    exit 0
fi
if [ ! -f "$carla_root/.ready" ]; then
    additional="$runtime/AdditionalMaps_0.9.15.tar.gz"
    fetch "$bucket/AdditionalMaps_0.9.15.tar.gz" "$additional" 7375946087
    tar -xzf "$additional" --no-same-owner -C "$carla_root"
    touch "$carla_root/.ready"
    rm -- "$additional"
fi

lead="$runtime/lead"
if [ ! -d "$lead/.git" ]; then
    git clone --depth 1 --branch v.1.5.1 https://github.com/kesai-labs/lead.git "$lead"
fi
test "$(git -C "$lead" rev-parse HEAD)" = "$lead_commit"
printf 'CARLA_ROOT=%s\nLEAD_OUTPUT_DIR_ROOT=%s\n' "$carla_root" "$repo/runs" >"$lead/.env"

weights="$runtime/visiononly_resnet34_v1.5.1/seed0"
mkdir -p "$weights"
source_url="https://huggingface.co/ln2697/transfuser-carla-123d/resolve/$weights_revision/visiononly_resnet34_v1.5.1/seed0"
fetch "$source_url/model_0030.pth" "$weights/model_0030.pth" 256565012
fetch "$source_url/config.yaml" "$weights/config.yaml" 28483
(cd "$weights" && sha256sum -c <<'SUMS'
807839b53d82347da7911a94a44b7d9dd23afbbb0080ca6c04360d91713c71d3  model_0030.pth
2c01fa4193125200424c276a2c300b0fd9b3ee18cc09e439442ae99bd78ab1dd  config.yaml
SUMS
)
# The release defaults to the 0.9.16 Python API. The vendored evaluator can
# use 0.9.15, as required by this project's Bench2Drive server.
printf 'carla==0.9.15\n' >"$runtime/lead-overrides.txt"
if [ ! -x "$runtime/lead-venv/bin/python" ]; then
    uv venv "$runtime/lead-venv" --python 3.10
fi
uv pip install --python "$runtime/lead-venv/bin/python" --torch-backend=cu128 \
    --overrides "$runtime/lead-overrides.txt" -e "$lead"
if [ ! -x "$runtime/lab-venv/bin/python" ]; then
    uv venv "$runtime/lab-venv" --python 3.10
fi
uv pip install --python "$runtime/lab-venv/bin/python" --torch-backend=cu128 \
    'torch==2.8' -e "$repo[carla]"
"$runtime/lead-venv/bin/python" -c 'import carla, torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
printf 'GPU setup ready in %s\n' "$runtime"
