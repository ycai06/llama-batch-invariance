#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/build/bin:$PWD/tools/cuda/lib:$PWD/tools/cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p results
for mode in off on; do
    args=(batch -b CUDA0 -o MUL_MAT -p 'type_a=iq(3_s|4_xs),')
    logfile="results/kernel-$mode.log"
    rc=0
    if [[ $mode == off ]]; then
        LLAMA_TEST_BATCH_INVARIANT_DISABLE=1 build/bin/test-backend-ops "${args[@]}" > "$logfile" 2>&1 || rc=$?
    else
        env -u LLAMA_TEST_BATCH_INVARIANT_DISABLE build/bin/test-backend-ops "${args[@]}" > "$logfile" 2>&1 || rc=$?
    fi
    echo "$rc" > "results/kernel-$mode.exit"
    grep -E 'MUL_MAT\(type_a=iq' "$logfile" | tail -1
done
g++ -std=c++17 -O2 token-probe.cpp -Illama.cpp/include -Illama.cpp/ggml/include -Lbuild/bin -lllama -lggml -lggml-base -o build/token-probe
printf 'invariant,ubatch,rep,prompt_tokens,ttft_ms,decode_tps,token_ids\n' >results/model.csv
for cfg in '0 1' '1 1' '1 8' '0 8'; do
    read -r flag batch <<< "$cfg"
    build/token-probe models/qwen-iq4-xs.gguf "$flag" "$batch" >>results/model.csv 2>"results/model-$flag-$batch.log"
done
python3 report.py results
