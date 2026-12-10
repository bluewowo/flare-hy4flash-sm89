#!/usr/bin/env bash
# Part 2: Serve Hy4-Flash SM89 FP8 on 4x RTX 4090 48G (TP4) using Flare v0.7.3
#
# Usage:
#   export WORK_DIR=/path/to/flare-hy4-work
#   export CUDA_VISIBLE_DEVICES=0,1,2,3
#   bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh \
#     "$WORK_DIR/cores/models/Hy4-flash-SM89-FP8/<exported-core>/model.safetensors"

set -euo pipefail

CORE="${1:?Usage: serve_tp4_fp8.sh <core/model.safetensors> [extra flare args...]}"
shift

WORK_DIR="${WORK_DIR:?Set WORK_DIR to your setup_env.sh workspace}"
FLARE_BIN="${FLARE_BIN:-$WORK_DIR/flare}"
CONFIG="${CONFIG:-$WORK_DIR/ignition.toml}"
PUBLISHER="${PUBLISHER:-$WORK_DIR/development-publisher.json}"
TRUST_STORE="${TRUST_STORE:-$WORK_DIR/trust.toml}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export B12X_PCIE_DMA_HIER4X2=0
export B12X_PCIE_DMA_FP8=i6_ring
export B12X_ONESHOT_HIER4X2_QUANT=0
export HF_HUB_OFFLINE=1

FINGERPRINT="$(python3 - "$PUBLISHER" << 'PY'
import base64, hashlib, json, sys
profile = json.load(open(sys.argv[1]))
entry = profile[0] if isinstance(profile, list) else profile
key = entry["public_key"]
raw = bytes(key) if isinstance(key, list) else base64.b64decode(key)
print(hashlib.sha256(raw).hexdigest())
PY
)"

ulimit -Sn 65536

exec "$FLARE_BIN" run "$CORE" \
  --config "$CONFIG" \
  --publisher-keys "$PUBLISHER" \
  --trust-store "$TRUST_STORE" \
  --dangerously-accept-publisher local-development \
  --dangerously-approve-key "$FINGERPRINT" \
  --gpus 0,1,2,3 \
  --bypass-performance-check \
  --embedding-table-storage ram \
  --kv-cache-limit memory \
  --host-prefix-cache-limit "${HOST_PREFIX_CACHE_LIMIT:-64G}" \
  --mtp-draft-tokens 2 \
  --no-mtp-adaptive-verification \
  --scheduler-policy balanced \
  --host "${FLARE_HOST:-0.0.0.0}" \
  --port "${FLARE_PORT:-8075}" \
  "$@"
