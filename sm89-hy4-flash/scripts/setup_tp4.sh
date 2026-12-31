#!/usr/bin/env bash
set -euo pipefail
work=${WORK_DIR:?}
pack=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(dirname "$pack")
jobs=${JOBS:-12}
command -v git >/dev/null || { echo "Missing build dependency git" >&2; exit 1; }
# A ZIP nested inside another repository must never archive the parent's HEAD.
if [[ ! -d "$work/runtime" ]]; then
    if [[ $(git -C "$root" rev-parse --show-toplevel 2>/dev/null) != "$root" ]] ||
       ! git -C "$root" cat-file -e HEAD:flare-cli/Cargo.toml 2>/dev/null; then
        echo "Build from a Git checkout. Run git clone https://github.com/bluewowo/flare-hy4flash-sm89.git and keep .git" >&2
        exit 2
    fi
fi
for tool in cmake nasm protoc pkg-config nvcc cargo rustc flock tar; do
    command -v "$tool" >/dev/null || { echo "Missing build dependency $tool" >&2; exit 1; }
done
if [[ ${1:-} == hy41-tp2-mxfp4-w12v3 ]]; then
    "$pack/scripts/prepare_runtime.sh" "$work/runtime"
fi
mkdir -p "$work"/{tmp,native,src,logs,bin}
cd "$work"
if [[ ! -e venv/bin/python ]]; then
    "${PYTHON_BIN:-python3.12}" -m venv venv
fi
py=$work/venv/bin/python
"$py" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
if [[ ! -e venv/.dependencies ]]; then
    "$py" -m pip install 'setuptools>=77' wheel 'maturin>=1.9,<2' packaging
    "$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu132 torch==2.14.1+cu132 torchvision==0.29.1+cu132
    "$py" -m pip install -r "$pack/requirements-tp4.txt"
    "$py" -m pip check
    "$py" -c 'import torch, triton, cryptography, google.protobuf, safetensors, transformers, rich, accelerate, PIL, numpy, huggingface_hub'
    touch venv/.dependencies
fi
# Each patch set is tied to a specific source commit. Never reset a user's checkout.
fetch_source() {
    local attempt
    for attempt in 1 2 3; do
        if git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=90 "$@"; then
            return 0
        fi
        if [[ $attempt != 3 ]]; then sleep "$((attempt * 3))"; fi
    done
    return 1
}
checkout() {
    local name=$1 repo=$2 rev=$3
    shift 3
    local d="$work/src/$name" tmp key patch
    key=$( { echo "$rev"; for patch in "$@"; do sha256sum < "$pack/patches/$patch"; done; } | sha256sum | cut -d' ' -f1)
    if [[ -f "$d/.tp4-source" && $(cat "$d/.tp4-source") == "$key" && $(git -C "$d" rev-parse HEAD) == "$rev" ]]; then return; fi
    [[ ! -e "$d" ]] || { echo "Unrecognized or changed source $d. Choose a fresh WORK_DIR." >&2; exit 1; }
    tmp=$(mktemp -d "$work/src/$name.XXXXXXXX")
    git -C "$tmp" init -q
    git -C "$tmp" remote add origin "https://github.com/hughmadden/$repo.git"
    fetch_source -C "$tmp" fetch -q --depth 1 origin "$rev"
    git -C "$tmp" checkout -q --detach "$rev"
    for patch in "$@"; do git -C "$tmp" apply "$pack/patches/$patch"; done
    if [[ "$name" == flashinfer ]]; then
        fetch_source -C "$tmp" submodule update --init --depth 1 -- 3rdparty/cutlass 3rdparty/cccl 3rdparty/spdlog
    fi
    echo "$key" > "$tmp/.tp4-source"
    mv "$tmp" "$d"
}
checkout ignition-python hyperflare-inference 543d9c55b5d853f6bd629a7d6759c59dc423aec1 ignition-hy4-543d9c5.patch
checkout hyperflare-exporter hyperflare-inference 3627402b0d56f75592bf176ea3527df41d314052 ignition-exporter-3627402-ad102.patch
checkout hyperflare-recipes hyperflare-recipes 0defd0de8ba0525adf8867f78dd6c8b942c14946 hyperflare-recipes-sm89-hy4.patch hyperflare-recipes-sm89-v2-fp8-unlock.patch
checkout flashinfer flashinfer 9bf66487cd30170a4925821261eb2cfd4d34020f flashinfer-sm89-hy4.patch
cp "$pack"/kernels/{dense_mla_sm89,sm89_fp8_moe,sm89_prefill_fp8_dense}.py src/hyperflare-recipes/hyperflare_recipes/components/
if [[ ! -e src/flashinfer/flashinfer/data/include ]]; then
    (cd src/flashinfer && "$py" -c 'import build_backend as b; b._create_data_dir(use_symlinks=True)')
fi
if [[ ! -d runtime ]]; then
    tree=$(mktemp -d "$work/runtime.XXXXXXXX")
    git -C "$root" archive HEAD | tar xf - -C "$tree"
    (cd "$tree" && git apply "$pack/patches/helios-tp4-reuse-and-rank-placement.patch")
    if [[ ${1:-} == hy41-tp4-k128-4096-tuned ]]; then
        (cd "$tree" && git apply "$pack/patches/hy41-tp4-full-batch.patch")
    elif [[ ${1:-} == hy41-tp2-mxfp4-4096 ]]; then
        (cd "$tree" && git apply "$pack/patches/helios-hy41-tp2.patch")
    elif [[ ${1:-} == hy41-tp2-mxfp4-short8 || ${1:-} == hy41-tp2-mxfp4-short8[cd] ]]; then
        # All eight-slot profiles export the same full catalog.
        (cd "$tree" && git apply --exclude=helios/src/runtime_core/selection.rs "$pack/patches/helios-hy41-tp2.patch")
        if [[ $1 == hy41-tp2-mxfp4-short8[cd] ]]; then
            (cd "$tree" && git apply "$pack/patches/hy41-tp2-compact.patch")
        fi
        if [[ $1 == hy41-tp2-mxfp4-short8d ]]; then
            (cd "$tree" && git apply "$pack/patches/hy41-tp2-material-anchor.patch")
        fi
    fi
    mv "$tree" runtime
fi
# W12 source validation cannot establish which binary was left in bin/.
if [[ ${1:-} == hy41-tp2-mxfp4-w12v3 || ! -x bin/flare ]]; then
    cargo build --release --locked -j "$jobs" --manifest-path runtime/flare-cli/Cargo.toml --bin flare --target-dir "$work/target"
    replacement=$(mktemp bin/flare.XXXXXXXX)
    install -m 755 target/release/flare "$replacement"
    mv -fT "$replacement" bin/flare
fi
if [[ ! -f native/.installed ]]; then
    (cd src/hyperflare-exporter/heliopause && maturin build --locked --release --compatibility linux --interpreter "$py" -j "$jobs" -o "$work/native")
    "$py" -m zipfile -e native/flare_heliopause-*-linux_x86_64.whl native/
    touch native/.installed
fi
