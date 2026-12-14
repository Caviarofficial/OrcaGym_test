#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
backend=${1:-core-mujoco}
episode=${2:-1}
runtime="$root/.run-linux"
python="$runtime/venv/bin/python"
archive="$root/runtime/cpython-3.11.15+20260728-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
lock="$root/runtime/linux311.lock"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export ORCA_LIBERO_CACHE="$runtime/cache" ORCA_LIBERO_CHECKOUT="$root/source/LIBERO" ORCA_LIBERO_DATASETS="$root/datasets"
if [[ ! -x "$runtime/python/bin/python3.11" ]]; then
    mkdir -p "$runtime"
    echo "39dfd79560d9b0c22ce7d16bccc171ed93537331a8c26a8aebe960301621b65e  $archive" | sha256sum --check --status
    tar -xzf "$archive" -C "$runtime"
fi
base="$runtime/python/bin/python3.11"
lock_hash=$(sha256sum "$lock" | cut -d' ' -f1)
if [[ "$backend" == "--verify" ]]; then
    exec "$base" "$root/verify_assets.py"
fi
if [[ ! -x "$python" || ! -f "$runtime/installed" || $(cat "$runtime/installed") != "$lock_hash" ]]; then
    "$base" "$root/verify_assets.py"
    "$base" -m venv --without-pip "$runtime/venv"
    "$base" -m pip --python "$python" install --no-index --no-cache-dir --no-deps --require-hashes --find-links "$root/runtime/wheels" -r "$lock"
    "$base" -m pip --python "$python" check
    echo "$lock_hash" > "$runtime/installed"
fi
"$python" "$root/pilot/prepare_runtime.py"
export MUJOCO_GL=${MUJOCO_GL:-egl}
"$python" "$root/pilot/prepare_demos.py" --episode "$episode"
"$python" "$root/pilot/run_pilot.py" --episode "$episode" --backend "$backend" --output "$root/runs/$backend/demo_$episode" "${@:3}"
