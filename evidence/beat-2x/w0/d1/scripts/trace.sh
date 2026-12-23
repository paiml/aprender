#!/usr/bin/env bash
# usage: trace.sh <1.5b|7b> <default|mwv> : kernel names launched by a short parity run (proof only, no rate)
set -euo pipefail
model=$1; mode=$2
apr=bin/apr-x86_64-unknown-linux-gnu-cuda/apr
m=$HOME/models/qwen2.5-coder-${model}-instruct-q4_k_m.gguf
o=trace/${model}-${mode}
envs=(env -u MWV_Q4K); if [ "$mode" = mwv ]; then envs+=(MWV_Q4K=1); fi
"${envs[@]}" timeout -s KILL 240 nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o "$o" "$apr" parity "$m" --prompt "fn add(a: u32, b: u32) -> u32 {" --json -v > "$o.out" 2>&1
timeout -s KILL 200 nsys stats --report cuda_gpu_sum --format csv --force-export=true "$o.nsys-rep" > "$o.kernels.csv" 2> "$o.stats.err"
