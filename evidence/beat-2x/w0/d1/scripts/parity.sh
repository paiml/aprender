#!/usr/bin/env bash
# usage: parity.sh <1.5b|7b> <default|mwv> <text a|b>  (run from the d1 folder)
set -euo pipefail
model=$1; mode=$2; text=$3
apr=bin/apr-x86_64-unknown-linux-gnu-cuda/apr
m=$HOME/models/qwen2.5-coder-${model}-instruct-q4_k_m.gguf
out=parity-${model}-${mode}-${text}
{ date -u +%FT%TZ; uptime; nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; } > "$out.env"
envs=(env -u MWV_Q4K -u HW_DP4A_Q4K -u DP4A_Q4K -u WIDE_Q4K -u VECTORIZED_Q4K -u WIDE_Q4K_DISABLE -u MWV_Q6K -u HW_DP4A_Q6K -u DP4A_Q6K -u FUSED_GATE_UP)
if [ "$mode" = mwv ]; then envs+=(MWV_Q4K=1); fi
rc=0
"${envs[@]}" timeout -s KILL 540 "$apr" parity "$m" --prompt "$(cat text-${text}.txt)" --json -v > "$out.json" 2> "$out.stderr" || rc=$?
echo "rc=$rc" >> "$out.env"
echo "$out rc=$rc"
