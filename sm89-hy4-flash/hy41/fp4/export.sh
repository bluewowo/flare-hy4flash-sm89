#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
case ${1:-four} in
    four) slots=4; chunk=4096 ;;
    w12) slots=8; chunk=4096 ;;
    short8) slots=8; chunk=2048 ;;
    *) echo "Unknown Hy4.1 TP2 profile" >&2; exit 2 ;;
esac
exec python -u -m hyperflare_recipes.cli export "${CKPT:?}" \
    --config "${CFG:?}" \
    --repo-id local/hy41-flash-sm89-mxfp4 \
    --gpus 0,1 --max-concurrency "$slots" --prefill-chunk-size "$chunk" --image-concurrency 1 \
    --autotune-effort default --online-mxfp8 --online-mxfp8-scope all \
    --mtp-only --mtp-draft-tokens 2 --no-mtp-adaptive-verification \
    --compile-workers 4 --expert-scale-compression csf
