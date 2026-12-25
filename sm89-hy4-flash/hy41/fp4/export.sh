#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
exec python -u -m hyperflare_recipes.cli export "${CKPT:?}" \
    --config "${CFG:?}" \
    --repo-id local/hy41-flash-sm89-mxfp4 \
    --gpus 0,1 --max-concurrency 4 --prefill-chunk-size 4096 --image-concurrency 1 \
    --autotune-effort default --online-mxfp8 --online-mxfp8-scope all \
    --mtp-only --mtp-draft-tokens 2 --no-mtp-adaptive-verification \
    --compile-workers 4 --expert-scale-compression csf
