#!/usr/bin/env bash
# Serve a signed Hy4-Flash SM89 MXFP4 core on two 48 GB RTX 4090 GPUs.
#
# Use --vision-prefetch or --compact-moe after CORE only with the matched engine, placement and core.
# Usage:
#   export WORK_DIR=/path/to/flare-hy4-work
#   export CUDA_VISIBLE_DEVICES=0,1
#   bash sm89-hy4-flash/scripts/serve_tp2_mxfp4.sh \
#     "$WORK_DIR/cores/models/Hy4-flash-SM89-MXFP4/<exported-core>/model.safetensors"

set -euo pipefail

CORE="${1:?Usage: serve_tp2_mxfp4.sh CORE [--vision-prefetch | --compact-moe] [--check] [extra flare args...]}"
shift

WORK_DIR="${WORK_DIR:?Set WORK_DIR to your setup_env.sh workspace}"
profile=standard
case ${1:-} in
  --vision-prefetch)
    profile=vision-prefetch
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/vision-prefetch/flare}"
    placement=82ed6d4634bc122588edbeda1f5ab2c43be1134e24448777394102fe462d46cc
    manifest=f9c74e51d5a9af2c36410f16dda07a6c645150c56c681165330fef48c3df3ec8
    shift ;;
  --compact-moe)
    profile=compact
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/compact/flare}"
    placement=254563e15f53db6f457eb7eea628f700741bd4312f5ae30ee924f13d4cbc8e66
    manifest=d4c2f4be29f8d9991d95841fe9bc60bddce3158bbccdd489160818d9d3d871dc
    shift ;;
esac
check=false
if [[ ${1:-} == --check ]]; then
  check=true
  shift
fi

for arg in "$@"; do
  case $arg in
    --vision-prefetch|--compact-moe|--check)
      echo "Select at most one profile immediately after CORE, then optionally --check" >&2
      exit 2 ;;
  esac
done

verify_digest() {
  local actual
  actual=$(sha256sum < "$1")
  if [[ ${actual%% *} != "$2" ]]; then
    echo "Unexpected $3 digest for $1" >&2
    exit 1
  fi
}

if [[ $profile != standard ]]; then
  FLARE_BIN=$(realpath -e -- "$FLARE_BIN")
  # The executable resolves its placement relative to its physical path.
  verify_digest "$FLARE_BIN" c48311334f3193c3d17fb2c0b6b5b04764f372e67551b37720169614b3e06251 engine
  [[ ${FLARE_BIN##*/} == flare ]] || {
    echo "The compact executable must be named flare beside flare.placement.json" >&2
    exit 1
  }
  verify_digest "$FLARE_BIN.placement.json" "$placement" placement
  verify_digest "$CORE" "$manifest" manifest
  scheduling=(--scheduler-policy throughput --memory-limit=-1110M)
else
  if [[ -x "$WORK_DIR/bin/flare" ]]; then
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/bin/flare}"
  else
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/flare}"
  fi
  scheduling=(--scheduler-policy balanced --prefix-cache-memory "${PREFIX_CACHE_MEMORY:-${HOST_PREFIX_CACHE_LIMIT:-64G}}")
fi
CONFIG="${CONFIG:-$WORK_DIR/ignition.toml}"
PUBLISHER="${PUBLISHER:-$WORK_DIR/development-publisher.json}"
TRUST_STORE="${TRUST_STORE:-$WORK_DIR/trust.toml}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export HF_HUB_OFFLINE=1

if [[ $check == true || $profile != standard ]]; then
  [[ -x $FLARE_BIN && -s $CORE && -r $CONFIG && -r $PUBLISHER ]] || {
    echo "Check the engine, core, configuration and publisher paths" >&2
    exit 1
  }
fi

FINGERPRINT="$(python3 - "$PUBLISHER" << 'PY'
import base64, hashlib, json, sys
profile = json.load(open(sys.argv[1]))
entry = profile[0] if isinstance(profile, list) else profile
key = entry["public_key"]
raw = bytes(key) if isinstance(key, list) else base64.b64decode(key)
print(hashlib.sha256(raw).hexdigest())
PY
)"

if [[ $check == true ]]; then
  printf 'TP2 %s profile, engine %s, core %s\n' "$profile" "$FLARE_BIN" "$CORE"
  exec "$FLARE_BIN" --version
fi

ulimit -Sn 65536

exec "$FLARE_BIN" run "$CORE" \
  --config "$CONFIG" \
  --publisher-keys "$PUBLISHER" \
  --trust-store "$TRUST_STORE" \
  --dangerously-accept-publisher local-development \
  --dangerously-approve-key "$FINGERPRINT" \
  --gpus 0,1 \
  --bypass-performance-check \
  --embedding-table-storage ram \
  --kv-cache-limit memory \
  "${scheduling[@]}" \
  --mtp-draft-tokens 2 \
  --no-mtp-adaptive-verification \
  --host "${FLARE_HOST:-0.0.0.0}" \
  --port "${FLARE_PORT:-8075}" \
  "$@"
