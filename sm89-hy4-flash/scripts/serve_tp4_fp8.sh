#!/usr/bin/env bash
# Part 2: Serve Hy4-Flash SM89 FP8 on 4x RTX 4090 48G (TP4) using Flare v0.7.3
#
# Modes (optional first flag immediately after CORE):
#   (none)              : Generic standard mode (balanced scheduler, no placement digest gate).
#   --custom-profile    : Self-built engine (with helios-tp4-reuse-and-rank-placement.patch) +
#                         self-generated <executable>.placement.json + throughput scheduler.
#                         Does NOT require reference 165 build SHA-256 digests.
#   --fast-vision-600k  : Reference 607,232-KV profile (strict SHA-256 verification).
#   --fast-vision       : Reference 597,760-KV profile (strict SHA-256 verification).
#   --max-kv            : Reference 706,304-KV profile (strict SHA-256 verification).
#
# Memory note:
#   Engram tables occupy ~60.9 GiB host RAM. On 128 GiB RAM machines, set:
#     PREFIX_CACHE_MEMORY=16G  (or 24G) instead of the default 64G!
#
# Usage:
#   export WORK_DIR=/path/to/flare-hy4-work
#   export CUDA_VISIBLE_DEVICES=0,1,2,3
#   bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh \
#     "$WORK_DIR/cores/models/Hy4-flash-SM89-FP8/<exported-core>/model.safetensors" \
#     [--custom-profile | --fast-vision-600k | --fast-vision | --max-kv] [--check] [extra flare args...]

set -euo pipefail

CORE="${1:?Usage: serve_tp4_fp8.sh CORE [--custom-profile | --fast-vision-600k | --fast-vision | --max-kv] [--check] [extra flare args...]}"
shift

WORK_DIR="${WORK_DIR:?Set WORK_DIR to your setup_env.sh workspace}"
PREFIX_MEM="${PREFIX_CACHE_MEMORY:-${HOST_PREFIX_CACHE_LIMIT:-64G}}"

profile=standard
case ${1:-} in
  --custom-profile)
    profile=custom
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/flare}"
    shift ;;
  --fast-vision-600k)
    profile=fast-vision-600k
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/tp4-fp8-opt/flare-hy4-tp4}"
    placement=2b6b9b501a47211d9cb12269752b3cb66f3f6084b3b091911218ea71de727659
    manifest=6b42e9493aea2e16ae0d8b51af6fa9c7f8a2ccc3fac492063f832b9b4e098657
    shift ;;
  --fast-vision)
    profile=fast-vision
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/tp4-fp8-opt/flare-hy4-tp4}"
    placement=d793554ae248bf20e70d0a5f19da963e42c8758738c11365913a99b67c7699a0
    manifest=6b42e9493aea2e16ae0d8b51af6fa9c7f8a2ccc3fac492063f832b9b4e098657
    shift ;;
  --max-kv)
    profile=max-kv
    FLARE_BIN="${FLARE_BIN:-$WORK_DIR/tp4-fp8-opt/flare-hy4-tp4}"
    placement=588985acd47ab0bd2f2770f08b9a9c3c46d8095faf1dde1df9a93834ce43b64c
    manifest=6b42e9493aea2e16ae0d8b51af6fa9c7f8a2ccc3fac492063f832b9b4e098657
    shift ;;
esac

check=false
if [[ ${1:-} == --check ]]; then
  check=true
  shift
fi

for arg in "$@"; do
  case $arg in
    --custom-profile|--fast-vision-600k|--fast-vision|--max-kv|--check)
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

validate_placement_json() {
  python3 - "$1" << 'PY'
import json, sys
path = sys.argv[1]
plans = json.load(open(path))
assert isinstance(plans, list) and len(plans) > 0, "placement must be a non-empty JSON list"
for p in plans:
    assert "allocation" in p and "size_mib" in p and "host_ranges_mib" in p
    cursor = 0
    for start, end in p["host_ranges_mib"]:
        assert cursor <= start < end <= p["size_mib"] and start % 2 == 0 and end % 2 == 0, (
            f"invalid 2 MiB-aligned range [{start}, {end}] in {p['allocation']}"
        )
        cursor = end
PY
}

if [[ $profile == custom ]]; then
  FLARE_BIN=$(realpath -e -- "$FLARE_BIN")
  PLACE_FILE="${FLARE_BIN%.*}.placement.json"
  # Rust Path::with_extension replaces extension if present, else appends .placement.json
  if [[ $(basename -- "$FLARE_BIN") != *.* ]]; then
    PLACE_FILE="${FLARE_BIN}.placement.json"
  fi
  if [[ -r "$PLACE_FILE" ]]; then
    validate_placement_json "$PLACE_FILE"
  else
    echo "Warning: placement file not found at $PLACE_FILE (continuing without VMM host placement)" >&2
  fi
  scheduling=(--scheduler-policy "${HY4_SCHEDULER:-throughput}" --prefix-cache-memory "$PREFIX_MEM")
elif [[ $profile != standard ]]; then
  FLARE_BIN=$(realpath -e -- "$FLARE_BIN")
  verify_digest "$FLARE_BIN" 982427e0c0b0aac6e7a7cbd42e5003cb384658648f7c6c8f5f3cf744fbc68707 engine
  verify_digest "$FLARE_BIN.placement.json" "$placement" placement
  verify_digest "$CORE" "$manifest" manifest
  scheduling=(--scheduler-policy throughput --prefix-cache-memory "$PREFIX_MEM")
else
  FLARE_BIN="${FLARE_BIN:-$WORK_DIR/flare}"
  scheduling=(--scheduler-policy balanced --prefix-cache-memory "$PREFIX_MEM")
fi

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

if [[ $check == true || $profile != standard ]]; then
  [[ -x $FLARE_BIN && -s $CORE && -r $CONFIG && -r $TRUST_STORE ]] || {
    echo "Check the engine, core, configuration and trust store paths" >&2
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
  printf 'TP4 FP8 %s profile, engine %s, core %s, prefix_cache_memory %s\n' \
    "$profile" "$FLARE_BIN" "$CORE" "$PREFIX_MEM"
  exec "$FLARE_BIN" --version
fi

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
  "${scheduling[@]}" \
  --mtp-draft-tokens 2 \
  --no-mtp-adaptive-verification \
  --host "${FLARE_HOST:-0.0.0.0}" \
  --port "${FLARE_PORT:-8075}" \
  "$@"
