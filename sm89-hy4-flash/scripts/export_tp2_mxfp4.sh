#!/usr/bin/env bash
# Part 1: Export Hy4-Flash SM89 MXFP4 native core for 2x RTX 4090 48G (TP2)
#
# Key verified optimizations included:
#   - Full 16384-patch (2048x2048 px) HD Vision preserved (--image-concurrency 1)
#   - SM89 Wave-13C MXFP4-CSF MoE tuned trio (FC1_WARPS=8, ROUTE_GROUP_WIDE=1, BN256_MIN_M=6)
#   - Bit-exact TP2 column-sharded embed_tokens (HY4_SHARDED_EMBEDDING=1, -354 MiB/GPU)
#   - Streamlined 36-graph catalog (--mtp-only --mtp-draft-tokens 2 --no-mtp-adaptive-verification)
#   - Default autotuning unlocked on 48G GPUs (HY4_TUNING_HEADROOM_MB=0)
#   - Online MXFP8 dense projections (--online-mxfp8) + PREFILL_CHUNK=8192
#
# Usage:
#   export WORK_DIR=/path/to/flare-hy4-work
#   export CKPT=/path/to/Hy4-flash-SM89-MXFP4
#   export CUDA_VISIBLE_DEVICES=0,1   # Pick two GPUs on the same PCIe switch (PIX) if available!
#   bash sm89-hy4-flash/scripts/export_tp2_mxfp4.sh

set -euo pipefail

WORK_DIR="${WORK_DIR:?Set WORK_DIR to your setup_env.sh workspace}"
CKPT="${CKPT:?Set CKPT to your converted Hy4-flash-SM89-MXFP4 directory}"
CFG="${CFG:-$WORK_DIR/ignition.toml}"
IGNITION="${IGNITION:-}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export HF_HUB_OFFLINE=1

# SM89 Wave-13C MXFP4-CSF MoE tuned defaults for RTX 4090 (128 SM, E=512, topk=16)
export B12X_SM89_MOE_FC1_WARPS="${B12X_SM89_MOE_FC1_WARPS:-8}"
export B12X_SM89_MOE_ROUTE_GROUP_WIDE="${B12X_SM89_MOE_ROUTE_GROUP_WIDE:-1}"
export B12X_SM89_W13C_FC2_BN256_MIN_M="${B12X_SM89_W13C_FC2_BN256_MIN_M:-6}"
export B12X_W4A16_SMALL_M_HOST_BARRIER_RESET=0

# Bit-exact sharded embedding (-354 MiB/GPU) & 48G autotune scratch unlock
export HY4_SHARDED_EMBEDDING="${HY4_SHARDED_EMBEDDING:-1}"
export HY4_TUNING_HEADROOM_MB="${HY4_TUNING_HEADROOM_MB:-0}"

# SM89 V2 FP8 Dense Prefill (unleashes 660 TFLOPS FP8 on unlocked RTX 4090; set =0 to disable)
export SM89_PREFILL_FP8_DENSE="${SM89_PREFILL_FP8_DENSE:-1}"
export SM89_PREFILL_FP8_DENSE_MODE="${SM89_PREFILL_FP8_DENSE_MODE:-hybrid}"

# NOTE: Never set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True during ignition export!
unset PYTORCH_CUDA_ALLOC_CONF || true

if [[ -d "$WORK_DIR/exporter-overlay/ignition" ]]; then
  export PYTHONPATH="$WORK_DIR/exporter-overlay${PYTHONPATH:+:$PYTHONPATH}"
fi

if [[ -n "$IGNITION" ]]; then
  runner=("$IGNITION")
elif [[ -x "$WORK_DIR/venv/bin/python" ]]; then
  runner=("$WORK_DIR/venv/bin/python" -m hyperflare_recipes.cli)
  export PYTHONPATH="$WORK_DIR/native:$WORK_DIR/src/ignition-python:$WORK_DIR/src/hyperflare-recipes:$WORK_DIR/src/flashinfer:$WORK_DIR/src/flashinfer/flashinfer/experimental/b12x/_compat"
else
  runner=(ignition)
fi
exec "${runner[@]}" export "$CKPT" \
  --config "$CFG" \
  --repo-id local/hy4-flash-sm89-mxfp4 \
  --gpus 0,1 \
  --max-concurrency "${MAX_CONCURRENCY:-4}" \
  --prefill-chunk-size "${PREFILL_CHUNK:-8192}" \
  --image-concurrency "${IMAGE_CONCURRENCY:-1}" \
  --autotune-effort "${AUTOTUNE_EFFORT:-default}" \
  --online-mxfp8 \
  --mtp-only \
  --mtp-draft-tokens 2 \
  --no-mtp-adaptive-verification \
  --compile-workers "${COMPILE_WORKERS:-4}" \
  "$@"
