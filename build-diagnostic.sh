#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
src="$PWD/build/diagnostic-src"
if [[ ! -e "$src/.git" ]]; then
    git -C llama.cpp worktree add --detach "$src" "$(cat revision.txt)"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$(cat revision.txt)" ]]
if ! git -C "$src" apply --reverse --check "$PWD/single-column.patch" 2>/dev/null; then
    git -C "$src" apply "$PWD/single-column.patch"
fi
export CUDAToolkit_ROOT="$PWD/tools/cuda"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
cmake -S "$src" -B build/diagnostic -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDAToolkit_ROOT/bin/nvcc" -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build/diagnostic --target llama --parallel 6
g++ -std=c++17 -O2 token-probe.cpp -I"$src/include" -I"$src/ggml/include" -Lbuild/diagnostic/bin -Wl,-rpath-link,build/diagnostic/bin -lllama -lggml -lggml-base -o build/diagnostic/probe
