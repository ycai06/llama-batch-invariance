#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=$(cat revision.txt)
if [[ ! -d llama.cpp/.git ]]; then
    git init -q llama.cpp
    git -C llama.cpp fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
    git -C llama.cpp checkout --detach FETCH_HEAD
fi
[[ $(git -C llama.cpp rev-parse HEAD) == "$rev" ]] || { echo "Unexpected llama.cpp revision" >&2; exit 1; }
if ! git -C llama.cpp apply --reverse --check ../issue-28111.patch 2>/dev/null; then
    git -C llama.cpp apply ../issue-28111.patch
fi
if [[ ! -x tools/cuda/bin/nvcc ]]; then
    micromamba create -y -p "$PWD/tools/cuda" --file toolchain.lock
fi
mkdir -p models
if ! sha256sum --check --status model.sha256; then
    curl -fL --retry 3 -o models/download.part https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-IQ4_XS.gguf
    echo "$(cut -d' ' -f1 model.sha256)  models/download.part" | sha256sum --check
    mv models/download.part models/qwen-iq4-xs.gguf
fi
