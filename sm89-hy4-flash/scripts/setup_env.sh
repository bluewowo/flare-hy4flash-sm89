#!/usr/bin/env bash
# Compatibility entry for callers that set WORK_DIR before preparing TP2.
set -euo pipefail
exec bash "$(dirname "$0")/../tp2.sh" setup "${WORK_DIR:?Choose a private TP2 directory outside the checkout}"
