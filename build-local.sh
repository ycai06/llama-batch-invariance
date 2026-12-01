#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDAToolkit_ROOT="$PWD/tools/cuda"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDAToolkit_ROOT/lib:$CUDAToolkit_ROOT/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S llama.cpp -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDAToolkit_ROOT/bin/nvcc" -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build --target test-backend-ops --parallel 6
