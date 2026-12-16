#!/usr/bin/env bash
# Part 2: Export Hy4-Flash SM89 FP8 native core for 4x RTX 4090 48G (TP4)
#
# Profiles (via PREFILL_CHUNK):
#   - PREFILL_CHUNK=8192 (default, Speed profile):
#       ~556,032 GPU KV tokens (+56 GiB RAM), 9,834 t/s Prefill, 444.3 t/s HW / 403.2 t/s E2E (C=4)
#   - PREFILL_CHUNK=4096 (Max-Context profile):
#       ~648,000+ GPU KV tokens (+56 GiB RAM), ~9,200-9,400 t/s Prefill, identical 444.3 t/s Decode!
#
# Usage:
#   export WORK_DIR=/path/to/flare-hy4-work
#   export CKPT=/path/to/Hy4-flash-SM89-FP8
#   export CUDA_VISIBLE_DEVICES=0,1,2,3   # Pick 4 GPUs on the same PCIe switch (e.g. PEX88096)!
#   bash sm89-hy4-flash/scripts/export_tp4_fp8.sh

set -euo pipefail

WORK_DIR="${WORK_DIR:?Set WORK_DIR to your setup_env.sh workspace}"
CKPT="${CKPT:?Set CKPT to your converted Hy4-flash-SM89-FP8 directory}"
CFG="${CFG:-$WORK_DIR/ignition.toml}"
IGNITION="${IGNITION:-$(which ignition)}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export HF_HUB_OFFLINE=1

# PCIe collective settings for 4x RTX 4090 on single PCIe switch
export B12X_PCIE_DMA_HIER4X2=0
export B12X_PCIE_DMA_FP8=i6_ring
export B12X_ONESHOT_HIER4X2_QUANT=0
export B12X_W4A16_SMALL_M_HOST_BARRIER_RESET=0

# Bit-exact TP4 sharded embedding (-531 MiB/GPU) & 48G autotune scratch unlock
export HY4_SHARDED_EMBEDDING="${HY4_SHARDED_EMBEDDING:-1}"
export HY4_TUNING_HEADROOM_MB="${HY4_TUNING_HEADROOM_MB:-0}"

# Prevent TorchInductor auxiliary GEMM/Conv micro-benchmark OOM in compile workers
# (preserves 100% of b12x autotuning and does not change torch_key())
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN
export TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS=ATEN

# SM89 V2 Unlocked 660 TFLOPS FP8: Dense Hybrid FP8 V2 + In-place K=128 W8A8 NoAtomic MoE
# (Set =0 to revert to legacy W8A16 BF16 prefill path; use an isolated forwards/ cache when toggling!)
export SM89_PREFILL_FP8_DENSE="${SM89_PREFILL_FP8_DENSE:-1}"
export SM89_PREFILL_FP8_DENSE_MODE="${SM89_PREFILL_FP8_DENSE_MODE:-hybrid}"
export SM89_PREFILL_FP8_MOE="${SM89_PREFILL_FP8_MOE:-1}"

# NOTE: Never set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True during ignition export!
unset PYTORCH_CUDA_ALLOC_CONF || true

if [[ -d "$WORK_DIR/exporter-overlay/ignition" ]]; then
  export PYTHONPATH="$WORK_DIR/exporter-overlay${PYTHONPATH:+:$PYTHONPATH}"
fi

exec "$IGNITION" export "$CKPT" \
  --config "$CFG" \
  --repo-id local/hy4-flash-sm89-fp8 \
  --gpus 0,1,2,3 \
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
