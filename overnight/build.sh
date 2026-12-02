#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
src="$PWD/build/search-src"
if [[ ! -e "$src/.git" ]]; then
    git init "$src"
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$(cat revision.txt)"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$(cat revision.txt)" ]]
if ! git -C "$src" apply --reverse --check "$PWD/overnight/search.patch" 2>/dev/null; then
    git -C "$src" apply "$PWD/overnight/search.patch"
fi
export CUDAToolkit_ROOT="$PWD/tools/cuda"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
cmake -S "$src" -B build/search -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDAToolkit_ROOT/bin/nvcc" -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build/search --target llama test-backend-ops --parallel 6
g++ -std=c++17 -O2 token-probe.cpp -I"$src/include" -I"$src/ggml/include" -Lbuild/search/bin -Wl,-rpath-link,build/search/bin -lllama -lggml -lggml-base -o build/search/probe
