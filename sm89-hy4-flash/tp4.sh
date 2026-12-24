#!/usr/bin/env bash
# Build and serve a local, signed Hy4 FP8 core on four SM89 cards.
set -euo pipefail
umask 077
pack=$(cd "$(dirname "$0")" && pwd -P)
action=${1:-help}
case "$action" in
  up|build|setup|serve|check|bench) ;;
  *) echo "Usage: bash sm89-hy4-flash/tp4.sh {up|build|setup|serve|check|bench} WORK_DIR [OFFICIAL_FP8_DIRECTORY]"; exit 2 ;;
esac
work=$(realpath -m -- "${2:?Specify a private workspace outside the checkout}")
case "$work/" in "$(dirname "$pack")/"*|"/") echo "Use a separate workspace" >&2; exit 2;; esac
export WORK_DIR=$work
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" CUDA_DEVICE_MAX_CONNECTIONS=32
export PATH="$work/venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE IGNITION PYTHONHOME PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
if [[ "$action" = up || "$action" = build || "$action" = setup ]]; then
    mkdir -p "$work"
    if [[ ! -O "$work" || -n $(find "$work" -maxdepth 0 -perm /077 -print) ]]; then
        echo "WORK_DIR must be private and owned by this user (mode 0700)" >&2
        exit 1
    fi
    exec 9>"$work/build.lock"
    flock -n 9 || { echo "A build already owns $work" >&2; exit 1; }
    bash "$pack/scripts/setup_tp4.sh"
fi
export PYTHONPATH="$work/native:$work/src/ignition-python:$work/src/hyperflare-recipes:$work/src/flashinfer:$work/src/flashinfer/flashinfer/experimental/b12x/_compat"
export TMPDIR="$work/tmp"
export HF_HUB_CACHE="$work/hub"
raw=${3:-}
if [[ -n $raw && ( $action = build || $action = up ) ]]; then raw=$(realpath -e -- "$raw"); fi
cd "$work"
ulimit -Sn 65536
exec "$work/venv/bin/python" "$pack/scripts/tp4.py" "$action" "$raw"
