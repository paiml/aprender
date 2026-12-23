#!/usr/bin/env bash
# usage: speed.sh <1.5b|7b> <aa|ab> <pairs> <deadline HH:MM UTC>  : alternating runs, order swaps each pair
# aa = default against itself; ab = default against MWV_Q4K=1. Rate = the program's tok_per_sec (writing).
set -euo pipefail
model=$1; kind=$2; pairs=$3; deadline=$4
apr=bin/apr-x86_64-unknown-linux-gnu-cuda/apr
m=$HOME/models/qwen2.5-coder-${model}-instruct-q4_k_m.gguf
prompt="Write a Rust function that sorts a vector and explain it."
mkdir -p /run/lock/fleet-gpu speed/raw
exec 8>/run/lock/fleet-gpu/gpu.lock; flock -w 600 8
exec 9>/tmp/apr-gpu.lock; flock -w 600 9
[ -s speed.csv ] || echo "model,kind,pair,arm,mode,utc,load1,gpu_util_before,gpu_mib_before,foreign_compute_apps,tok_per_sec,generation_ms,tokens_generated,backend_ran,tokens_sha256" > speed.csv
one() { # pair arm mode
  local envs=(env -u MWV_Q4K) out="speed/raw/${model}-${kind}-$1-$2.json" load gpu apps
  if [ "$3" = mwv ]; then envs+=(MWV_Q4K=1); fi
  load=$(cut -d' ' -f1 /proc/loadavg)
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  "${envs[@]}" timeout -s KILL 200 "$apr" run "$m" "$prompt" -n 128 --json > "$out" 2> "${out%.json}.err"
  sed -n '/^{/,$p' "$out" | jq -r --arg p "$model,$kind,$1,$2,$3,$(date -u +%T),$load,$gpu,$apps" --arg h "$(sed -n '/^{/,$p' "$out" | jq -c .tokens | sha256sum | cut -c1-16)" '[$p,.tok_per_sec,.generation_ms,.tokens_generated,.backend.ran,$h]|join(",")' >> speed.csv
}
other=mwv; [ "$kind" = aa ] && other=default
for i in $(seq 1 "$pairs"); do
  [[ "$(date -u +%H:%M)" < "$deadline" ]] || break
  if (( i % 2 )); then one "$i" A default; one "$i" B "$other"; else one "$i" B "$other"; one "$i" A default; fi
done
