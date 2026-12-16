#!/usr/bin/env bash
# End-to-end automated setup for Hy4-Flash on SM89 (RTX 4090 48G)
#
# What this script does:
#   1. Builds the Flare v0.7.3 + Hy4-Flash Rust serving binary (`flare`) from this repo.
#   2. Clones and patches the pinned exporter toolchain in $WORK_DIR/src:
#        - timothysu/hyperflare-inference @ 3627402 (ignition + flare_heliopause) + AD102 patch
#        - hughmadden/flashinfer @ 9bf66487 + SM89 dsa_indexer & unswizzled MXFP8 patch
#        - hughmadden/hyperflare-recipes @ 0defd0d + Hy4-Flash SM89 recipe & Triton kernels
#   3. Generates $WORK_DIR/ignition.toml and a local development publisher signing key.
#
# Prerequisites:
#   - Linux x86_64, CUDA Toolkit 12.8+ / 13.x (nvcc in PATH, CUDA_HOME set)
#   - Rust 1.94+ (cargo / rustc), cmake, nasm, protoc, liburing-dev, pkg-config
#   - Activated Python 3.12 virtualenv/conda env with PyTorch (CUDA 12.8+/13.x),
#     triton, maturin, safetensors, pillow, tokenizers, protobuf, huggingface_hub
#
# Usage:
#   export WORK_DIR=/path/to/flare-hy4-work
#   bash sm89-hy4-flash/scripts/setup_env.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PACK_DIR="$REPO_ROOT/sm89-hy4-flash"
WORK_DIR="${WORK_DIR:-$PWD/flare-hy4-work}"
PYTHON_BIN="${PYTHON_BIN:-$(which python3)}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
JOBS="${JOBS:-$(nproc)}"

echo "=== [0/5] Environment summary ==="
echo "  REPO_ROOT  : $REPO_ROOT"
echo "  WORK_DIR   : $WORK_DIR"
echo "  PYTHON_BIN : $PYTHON_BIN"
echo "  CUDA_HOME  : $CUDA_HOME"

for cmd in git cargo rustc cmake nasm protoc pkg-config nvcc; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "ERROR: required tool '$cmd' not found in PATH" >&2; exit 1; }
done

mkdir -p "$WORK_DIR"/{src,cores,kernel-cache,hf-cache,logs,exporter-overlay}

echo "=== [1/5] Build Flare v0.7.3 + Hy4-Flash serving binary ==="
(
  cd "$REPO_ROOT/flare-cli"
  cargo build --release --bin flare -j "$JOBS"
)
cp -f "$REPO_ROOT/target/release/flare" "$WORK_DIR/flare" 2>/dev/null \
  || cp -f "$REPO_ROOT/flare-cli/target/release/flare" "$WORK_DIR/flare"
chmod +x "$WORK_DIR/flare"
echo "  Built: $WORK_DIR/flare"

echo "=== [2/5] Prepare pinned Ignition + Heliopause exporter (3627402 + AD102 patch) ==="
EXPORTER_SRC="$WORK_DIR/src/hyperflare-exporter"
if [[ ! -d "$EXPORTER_SRC/.git" ]]; then
  git clone https://github.com/timothysu/hyperflare-inference.git "$EXPORTER_SRC"
fi
git -C "$EXPORTER_SRC" fetch --all --tags
git -C "$EXPORTER_SRC" checkout --force 3627402b0d56f75592bf176ea3527df41d314052
git -C "$EXPORTER_SRC" apply "$PACK_DIR/patches/ignition-exporter-3627402-ad102.patch"

"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$EXPORTER_SRC/ignition" || \
  cp -a "$EXPORTER_SRC/ignition" "$WORK_DIR/exporter-overlay/"
(
  cd "$EXPORTER_SRC/heliopause"
  maturin build --release --interpreter "$PYTHON_BIN"
  WHEEL="$(ls -t target/wheels/flare_heliopause-*.whl | head -n 1)"
  "$PYTHON_BIN" -m pip install --force-reinstall --no-deps "$WHEEL"
)

echo "=== [3/5] Prepare hughmadden/flashinfer (9bf66487) + SM89 Hy4 patches ==="
FI_SRC="$WORK_DIR/src/flashinfer"
if [[ ! -d "$FI_SRC/.git" ]]; then
  git clone https://github.com/hughmadden/flashinfer.git "$FI_SRC"
fi
git -C "$FI_SRC" fetch --all
git -C "$FI_SRC" checkout --force 9bf66487
git -C "$FI_SRC" apply "$PACK_DIR/patches/flashinfer-sm89-hy4.patch"
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$FI_SRC"

echo "=== [4/5] Prepare hughmadden/hyperflare-recipes (0defd0d) + SM89 Hy4 kernels ==="
REC_SRC="$WORK_DIR/src/hyperflare-recipes"
if [[ ! -d "$REC_SRC/.git" ]]; then
  git clone https://github.com/hughmadden/hyperflare-recipes.git "$REC_SRC"
fi
git -C "$REC_SRC" fetch --all
git -C "$REC_SRC" checkout --force 0defd0d
git -C "$REC_SRC" apply "$PACK_DIR/patches/hyperflare-recipes-sm89-hy4.patch"
git -C "$REC_SRC" apply "$PACK_DIR/patches/hyperflare-recipes-sm89-v2-fp8-unlock.patch"
cp -f "$PACK_DIR/kernels/dense_mla_sm89.py" "$REC_SRC/hyperflare_recipes/components/dense_mla_sm89.py"
cp -f "$PACK_DIR/kernels/sm89_fp8_moe.py" "$REC_SRC/hyperflare_recipes/components/sm89_fp8_moe.py"
cp -f "$PACK_DIR/kernels/sm89_prefill_fp8_dense.py" "$REC_SRC/hyperflare_recipes/components/sm89_prefill_fp8_dense.py"
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$REC_SRC"

echo "=== [5/5] Generate ignition.toml and local development publisher key ==="
if [[ ! -f "$WORK_DIR/ignition.toml" ]]; then
  sed "s|/path/to/flare-work|$WORK_DIR|g" "$PACK_DIR/config/ignition.example.toml" > "$WORK_DIR/ignition.toml"
fi
if [[ ! -f "$WORK_DIR/development-publisher.json" ]]; then
  "$PYTHON_BIN" - "$WORK_DIR/development-publisher.json" << "PY"
import base64, json, os, sys
from pathlib import Path
try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
    sk = Ed25519PrivateKey.generate()
    priv = list(sk.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()))
    pub = list(sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    Path(sys.argv[1]).write_text(json.dumps({
        "name": "local-development",
        "private_key": priv,
        "public_key": pub,
    }, indent=2) + "\n")
    print(f"  Generated local publisher key: {sys.argv[1]}")
except Exception as e:
    print(f"  NOTE: Could not auto-generate Ed25519 key ({e}); run 'ignition keygen' manually.", file=sys.stderr)
PY
fi

echo ""
echo "✅ Setup complete!"
echo "   WORK_DIR      : $WORK_DIR"
echo "   Flare binary  : $WORK_DIR/flare"
echo "   Ignition conf : $WORK_DIR/ignition.toml"
echo "   Next: convert official Hy4-flash weights with sm89-hy4-flash/converters/ and run export_tp2_mxfp4.sh or export_tp4_fp8.sh."
