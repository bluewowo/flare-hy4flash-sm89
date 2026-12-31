#!/usr/bin/env bash
# Keep the serving ABI separate from the pinned exporter.
set -euo pipefail
base=bf94837e48acaba844eea1718be6f32c2115d4c2
expected=34084bb102c665179a38da03816c89bef590549a
patch=$(cd "$(dirname "$0")/../patches" && pwd)/runtime-0711.patch
mkdir -p "${1:?missing runtime directory}"
cd "$1"
if [[ ! -d .git ]]; then
    [[ -z "$(ls -A)" ]] || { echo 'Use a fresh runtime directory' >&2; exit 1; }
    git init -q
    git remote add origin https://github.com/NVIDIA/hyperflare-inference.git
fi
if ! git rev-parse --verify --quiet HEAD >/dev/null; then
    [[ $(git remote get-url origin) == https://github.com/NVIDIA/hyperflare-inference.git ]] || exit 1
    git fetch -q --depth=1 origin "$base"
    git checkout -q --detach FETCH_HEAD
fi
[[ $(git rev-parse HEAD) == "$base" ]] || { echo 'Unexpected runtime base' >&2; exit 1; }
git diff --quiet
[[ -z "$(git ls-files --others --exclude-standard)" ]] || exit 1
if git diff --cached --quiet; then
    git apply --index --whitespace=nowarn "$patch"
fi
[[ $(git write-tree) == "$expected" ]] || { echo 'Unexpected runtime tree' >&2; exit 1; }
