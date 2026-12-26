#!/usr/bin/env bash
# The TP4 driver supplies the converted checkpoint and the local signing configuration.
set -euo pipefail

WORK_DIR="${WORK_DIR:?Set WORK_DIR to your private workspace}"
CKPT="${CKPT:?Set CKPT to your converted Hy4.1 K128 directory}"
CFG="${CFG:-$WORK_DIR/ignition.toml}"
IGNITION="${IGNITION:-}"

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

# Route long prefill through W8A8 MoE and hybrid FP8 projections.
export SM89_PREFILL_FP8_DENSE="${SM89_PREFILL_FP8_DENSE:-1}"
export SM89_PREFILL_FP8_DENSE_MODE="${SM89_PREFILL_FP8_DENSE_MODE:-hybrid}"
export SM89_PREFILL_FP8_MOE="${SM89_PREFILL_FP8_MOE:-1}"

# NOTE: Never set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True during ignition export!
unset PYTORCH_CUDA_ALLOC_CONF || true

if [[ -d "$WORK_DIR/exporter-overlay/ignition" ]]; then
  export PYTHONPATH="$WORK_DIR/exporter-overlay${PYTHONPATH:+:$PYTHONPATH}"
fi

chunk=8192
if [[ $(cat "$WORK_DIR/tensor-parallel") == hy41-tp4-k128-4096-tuned ]]; then
  chunk=4096
fi
if [[ -n "$IGNITION" ]]; then runner=("$IGNITION"); else runner=(python -m hyperflare_recipes.cli); fi
exec "${runner[@]}" export "$CKPT" \
  --config "$CFG" \
  --repo-id local/hy41-flash-sm89-k128-d4sync \
  --gpus 0,1,2,3 \
  --max-concurrency "8" \
  --prefill-chunk-size "$chunk" \
  --image-concurrency "1" \
  --autotune-effort "${AUTOTUNE_EFFORT:-default}" \
  --online-mxfp8 \
  --mtp-only \
  --mtp-draft-tokens 4 \
  --compile-workers "${COMPILE_WORKERS:-4}" \
  "$@"
