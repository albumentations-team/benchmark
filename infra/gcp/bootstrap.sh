#!/usr/bin/env bash
# Stage one frozen RGB run, execute it, then leave terminal cleanup to the controller.
set -Eeuo pipefail

readonly STATE_ROOT=/var/lib/augbench
readonly REQUEST_PATH="$STATE_ROOT/request.json"
readonly LOG_PATH="$STATE_ROOT/bootstrap.log"
readonly METADATA_URL=http://metadata.google.internal/computeMetadata/v1/instance/attributes/augbench-request-uri
readonly INSTANCE_ID_URL=http://metadata.google.internal/computeMetadata/v1/instance/id

request_field() {
  python3 -c '
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
for part in sys.argv[2].split("."):
    value = value[part]
print(value)
' "$REQUEST_PATH" "$1"
}

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return
  fi
  curl --fail --silent --show-error --location https://astral.sh/uv/install.sh | sh -s -- --quiet
  export PATH="/root/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1
}

requires_nvidia_media() {
  python3 -c '
import json, sys
config = json.load(open(sys.argv[1], encoding="utf-8"))["run"]["family_config"]
measurements = config.get("measurements")
selected = config["implementations"] if measurements is None else [
    implementation for implementations in measurements.values() for implementation in implementations
]
sys.exit("torchvision_gpu" not in selected)
' "$REQUEST_PATH"
}

requires_compiler() {
  python3 -c '
import json, sys
config = json.load(open(sys.argv[1], encoding="utf-8"))["run"]["family_config"]
sys.exit("training" not in config)
' "$REQUEST_PATH"
}

# torch.compile builds Triton launchers and host glue with gcc. Fail now instead of minutes into a cell.
# One cache directory per VM lets later jobs on this machine reuse earlier compilations.
stage_compiler_cache() {
  if ! command -v gcc >/dev/null 2>&1; then
    printf 'torch.compile needs a C compiler and gcc was not found on this image\n' >&2
    return 1
  fi
  export TORCHINDUCTOR_CACHE_DIR="$STATE_ROOT/inductor"
  mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
}

stage_nvidia_media() {
  local driver library installed media_dir temporary
  driver="$(nvidia-smi --id=0 --query-gpu=driver_version --format=csv,noheader)"
  if [[ ! "$driver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    printf 'Unexpected NVIDIA driver version: %s\n' "$driver" >&2
    return 1
  fi
  library="libnvcuvid.so.$driver"
  installed="$(ldconfig -p | awk '$1 == "libnvcuvid.so.1" && !found {print $NF; found=1}')"
  if [[ -n "$installed" && "$(basename "$(readlink -f "$installed")")" == "$library" ]]; then
    printf 'Using NVIDIA media library %s\n' "$installed"
    return
  fi

  # nvJPEG needs this driver library for the fixed-function JPEG engines.
  media_dir="$STATE_ROOT/nvidia-media"
  mkdir -p "$media_dir"
  if [[ ! -s "$media_dir/$library" ]]; then
    temporary="$(mktemp -d "$STATE_ROOT/downloads/nvidia-media.XXXXXX")"
    curl --fail --silent --show-error --location --retry 3 --max-time 180 \
      "https://us.download.nvidia.com/tesla/$driver/NVIDIA-Linux-x86_64-$driver.run" \
      --output "$temporary/driver.run"
    sh "$temporary/driver.run" --extract-only --target "$temporary/extracted"
    install -m 0755 "$temporary/extracted/$library" "$media_dir/$library"
    rm -rf "$temporary"
  fi
  ln -sfn "$library" "$media_dir/libnvcuvid.so.1"
  export AUGBENCH_NVIDIA_MEDIA_DIR="$media_dir"
  printf 'Using NVIDIA media library %s\n' "$media_dir/$library"
}

download_verified() {
  local uri="$1"
  local expected="$2"
  local target="$3"
  if [[ -f "$target" ]] && [[ "$(sha256sum "$target" | awk "{print \$1}")" == "$expected" ]]; then
    return
  fi
  local partial="${target}.partial"
  rm -f "$partial"
  gcloud storage cp --quiet "$uri" "$partial"
  printf '%s  %s\n' "$expected" "$partial" | sha256sum --check --status
  mv "$partial" "$target"
}

repair_python_links() {
  local environment_root="$1"
  local python_version="$2"
  local managed_python
  managed_python="$(uv python find --managed-python --resolve-links "$python_version")"
  rm -f "$environment_root/bin/python" "$environment_root/bin/python3" \
    "$environment_root/bin/python${python_version%.*}"
  ln -s "$managed_python" "$environment_root/bin/python"
  ln -s python "$environment_root/bin/python3"
  ln -s python "$environment_root/bin/python${python_version%.*}"
}

stage_environment() {
  local cache_uri="$1"
  local lock_path="$2"
  local lock_sha256="$3"
  local python_version="$4"
  local environment_root="$STATE_ROOT/environment"
  local cache_archive="$STATE_ROOT/downloads/environment.tar.gz"
  local cache_missing=false
  printf '%s  %s\n' "$lock_sha256" "$lock_path" | sha256sum --check --status
  if ! gcloud storage cp --quiet "$cache_uri" "$cache_archive"; then
    cache_missing=true
    rm -rf "$environment_root"
    uv python install --no-bin "$python_version"
    uv venv --relocatable --managed-python --link-mode copy --python "$python_version" "$environment_root"
  else
    rm -rf "$environment_root"
    mkdir -p "$environment_root"
    tar -xzf "$cache_archive" -C "$environment_root"
    uv python install --no-bin "$python_version"
  fi
  repair_python_links "$environment_root" "$python_version"
  uv pip sync --python "$environment_root/bin/python" --require-hashes --reinstall \
    --link-mode copy "$lock_path"
  if [[ "$cache_missing" == true ]]; then
    tar --exclude='bin/python*' -czf "$cache_archive" -C "$environment_root" .
    gcloud storage cp --quiet --if-generation-match=0 "$cache_archive" "$cache_uri" ||
      echo "Environment cache not uploaded (another VM may have published it first); continuing."
  fi
}

publish_log() {
  [[ -s "$LOG_PATH" && -f "$REQUEST_PATH" ]] || return 0
  local gcs_base_uri run_id instance_id
  gcs_base_uri="$(request_field gcs_base_uri)" || return 0
  run_id="$(request_field run.run_id)" || return 0
  instance_id="$(curl --fail --silent --show-error --header 'Metadata-Flavor: Google' "$INSTANCE_ID_URL" || hostname)"
  gcloud storage cp --quiet --if-generation-match=0 "$LOG_PATH" \
    "${gcs_base_uri%/}/runs/${run_id}/logs/bootstrap-${instance_id}.log" || true
}

finish() {
  local status=$?
  trap - EXIT
  set +e
  publish_log
  sync
  shutdown -h now || true
  exit "$status"
}
trap finish EXIT

mkdir -p "$STATE_ROOT/downloads"
exec > >(tee -a "$LOG_PATH") 2>&1

ensure_uv
request_uri="$(curl --fail --silent --show-error --header 'Metadata-Flavor: Google' "$METADATA_URL")"
gcloud storage cp --quiet "$request_uri" "$REQUEST_PATH"

if requires_nvidia_media; then
  stage_nvidia_media
fi

if requires_compiler; then
  stage_compiler_cache
fi

code_uri="$(request_field code_archive_uri)"
code_sha256="$(request_field run.inputs.code_archive_sha256)"
dataset_uri="$(request_field dataset_archive_uri)"
dataset_sha256="$(request_field dataset_archive_sha256)"
download_verified "$code_uri" "$code_sha256" "$STATE_ROOT/downloads/code.tar.gz"
download_verified "$dataset_uri" "$dataset_sha256" "$STATE_ROOT/downloads/dataset.tar"

readonly CODE_ROOT="$STATE_ROOT/code"
rm -rf "$CODE_ROOT"
mkdir -p "$CODE_ROOT"
tar -xzf "$STATE_ROOT/downloads/code.tar.gz" -C "$CODE_ROOT"

stage_environment \
  "$(request_field environment_cache_uri)" \
  "$CODE_ROOT/$(request_field environment_lock_path)" \
  "$(request_field environment_lock_sha256)" \
  "$(request_field environment_python_version)"

allsimd_lock="$CODE_ROOT/environments/rgb/pillow-allsimd.lock.txt"
allsimd_site="$STATE_ROOT/pillow-allsimd"
printf '%s  %s\n' "$(request_field run.inputs.environment_lock_sha256.pillow_allsimd)" "$allsimd_lock" \
  | sha256sum --check --status
uv pip install --python "$STATE_ROOT/environment/bin/python" --target "$allsimd_site" \
  --require-hashes --no-deps --only-binary :all: --reinstall --requirements "$allsimd_lock"
unset PILLOW_ALLSIMD_ISA
cd "$CODE_ROOT"
PYTHONPATH="$CODE_ROOT/src" "$STATE_ROOT/environment/bin/python" -m augbench.guest_worker \
  --request "$REQUEST_PATH" \
  --dataset-archive "$STATE_ROOT/downloads/dataset.tar" \
  --dataset-cache "$STATE_ROOT/datasets" \
  --pillow-allsimd-site "$allsimd_site"
