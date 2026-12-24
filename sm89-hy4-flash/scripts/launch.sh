#!/usr/bin/env bash
# Run each recipe with its own private workspace, publisher and captured graphs.
set -euo pipefail
umask 077
pack=$(cd "$(dirname "$0")/.." && pwd -P)
tp=$1
shift
case "$tp" in
    2) devices=0,1 ;;
    4) devices=0,1,2,3 ;;
    *) exit 2 ;;
esac
action=${1:-help}
case "$action" in
  up|build|setup|serve|check|bench) ;;
  *) echo "Usage: bash sm89-hy4-flash/tp$tp.sh {up|build|setup|serve|check|bench} WORK_DIR [OFFICIAL_FP8_DIRECTORY]"; exit 2 ;;
esac
work=$(realpath -m -- "${2:?Specify a private workspace outside the checkout}")
case "$work/" in "$(dirname "$pack")/"*|"/") echo "Use a separate workspace" >&2; exit 2;; esac
if [[ $# -gt 3 || ( $# -eq 3 && $action != build && $action != up ) ]]; then
    echo "Only up and build accept a source directory" >&2
    exit 2
fi
case "$work" in *[[:space:]:]*) echo "Avoid whitespace or colons in WORK_DIR" >&2; exit 2;; esac
case "$action" in up|build|setup) mkdir -p -m 700 -- "$work";; esac
if [[ ! -d "$work" || ! -O "$work" || $(stat -c %a -- "$work") != 700 ]]; then
    echo "WORK_DIR must be private and owned by this user (mode 0700)" >&2
    exit 1
fi
if [[ $action = up || $action = build || $action = setup ]]; then
    exec 9>"$work/build.lock"
    flock -n 9 || { echo "A build already owns $work" >&2; exit 1; }
    if [[ ! -f "$work/tensor-parallel" ]]; then
        if [[ "$tp" = 2 && -d "$work/cores" ]]; then
            echo "Use a fresh TP2 directory, separate from unmarked exports" >&2
            exit 1
        fi
        echo "$tp" > "$work/tensor-parallel"
    fi
fi
if [[ -e "$work/tensor-parallel" && $(cat "$work/tensor-parallel") != "$tp" ]]; then
    echo "Keep TP2 and TP4 in separate workspaces" >&2
    exit 1
fi
raw=${3:-}
if [[ -n $raw ]]; then raw=$(realpath -e -- "$raw"); fi
ulimit -Sn 65536
export WORK_DIR=$work
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$devices}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" CUDA_DEVICE_MAX_CONNECTIONS=32
export PATH="$work/venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE IGNITION PYTHONHOME PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
if [[ "$action" = up || "$action" = build || "$action" = setup ]]; then
    bash "$pack/scripts/setup_tp4.sh"
fi
export PYTHONPATH="$work/native:$work/src/ignition-python:$work/src/hyperflare-recipes:$work/src/flashinfer:$work/src/flashinfer/flashinfer/experimental/b12x/_compat"
export TMPDIR="$work/tmp"
export HF_HUB_CACHE="$work/hub"
cd "$work"
exec "$work/venv/bin/python" "$pack/scripts/tp4.py" "$action" "$raw" "$tp"
