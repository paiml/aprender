#!/bin/bash
# clean timing of turn 2, no tracer: apr against itself (10 pairs), then apr and llama-server alternating (12 pairs)
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd "$W" || exit 1
A=$W/bin/apr-aarch64-unknown-linux-gnu-cuda/apr M=$W/Qwen3.5-4B-Q4_K_M.gguf LS=$HOME/.local/bin/llama-server
R=$W/raw/clean; mkdir -p "$R"
mkdir -p /run/lock/fleet-gpu; exec 8>/run/lock/fleet-gpu/gpu.lock; flock -n 8 || { echo LOCKED-fleet; exit 3; }
exec 9>/tmp/apr-gpu.lock; flock -n 9 || { echo LOCKED-apr; exit 3; }
{ date -u +%FT%TZ; nvidia-smi --query-gpu=name,utilization.gpu,driver_version --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; uptime; } >"$R/idle.txt"
for p in 18570 18571; do curl -s -m 2 localhost:$p/health >/dev/null && { echo "port $p busy"; exit 3; }; done
PIDS=()
trap 'for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; done' EXIT
CUDA_MAX_BATCH=1 CUDA_BATCH_WINDOW_MS=0 timeout -s KILL 280 "$A" serve run "$M" --port 18570 --gpu-layers all >"$R/apr.log" 2>&1 8>&- 9>&- & PIDS+=($!)
timeout -s KILL 280 "$LS" -m "$M" -ngl 99 -c 4096 -np 1 --port 18571 -b 4096 -ub 4096 >"$R/llama.log" 2>&1 8>&- 9>&- & PIDS+=($!)
for p in 18570 18571; do curl -sf -m 100 -o /dev/null --retry 90 --retry-delay 1 --retry-all-errors localhost:$p/health || { echo "NO HEALTH $p"; exit 3; }; done
REP='The list consists entirely of the word "alpha" repeated many times.'
filler() { local s="Session $1. Remember this list." i; for ((i=0;i<1000;i++)); do s+=" alpha"; done; echo "$s Summarize the list in one sentence."; }
mk() { # mk N : request files for session N
  local u; u=$(filler $((4000+$1*41)))
  jq -nc --arg u "$u" '{model:"Qwen3.5-4B-Q4_K_M",messages:[{role:"user",content:$u}],max_tokens:32,temperature:0,stream:false,chat_template_kwargs:{enable_thinking:false}}' >"$R/t1-$1.req"
  jq -nc --arg u "$u" --arg a "$REP" '{model:"Qwen3.5-4B-Q4_K_M",messages:[{role:"user",content:$u},{role:"assistant",content:$a},{role:"user",content:"Now say it in three words."}],max_tokens:1,temperature:0,stream:false,chat_template_kwargs:{enable_thinking:false}}' >"$R/t2-$1.req"
}
ARGS=()
one() { # one TAG PORT N : turn 1 then timed turn 2 on the kept connection
  local t
  for t in 1 2; do
    [ ${#ARGS[@]} -gt 0 ] && ARGS+=(--next)
    ARGS+=(-s -m 60 -H 'content-type: application/json' -d "@$R/t$t-$3.req" -o "$R/$1-t$t-$3.out" -w "$1 $t $3 %{time_total} %{num_connects} %{http_code}\n" "http://localhost:$2/v1/chat/completions")
  done
}
n=10; mk 9; one warm 18570 9; one warm 18571 9
for ((i=0;i<10;i++)); do
  x=$n; y=$((n+1)); n=$((n+2)); mk $x; mk $y
  if ((i%2==0)); then one selfA 18570 $x; one selfB 18570 $y; else one selfB 18570 $y; one selfA 18570 $x; fi
done
for ((i=0;i<12;i++)); do
  x=$n; y=$((n+1)); n=$((n+2)); mk $x; mk $y
  if ((i%2==0)); then one apr 18570 $x; one llama 18571 $y; else one llama 18571 $y; one apr 18570 $x; fi
done
timeout 200 curl "${ARGS[@]}" >"$R/times.txt"; echo "curl rc=$?"
# token ids of turn 2, both servers, one session
ids_a=$(curl -s -m 30 localhost:18570/v1/chat/prompt-ids -H 'content-type: application/json' -d @"$R/t2-10.req")
p=$(curl -s -m 30 localhost:18571/apply-template -H 'content-type: application/json' -d @"$R/t2-10.req" | jq -r .prompt)
ids_l=$(jq -nc --arg p "$p" '{content:$p,add_special:true,parse_special:true}' | curl -s -m 30 localhost:18571/tokenize -H 'content-type: application/json' -d @-)
echo "$ids_a" >"$R/ids-apr.json"; echo "$ids_l" >"$R/ids-llama.json"
uptime >>"$R/idle.txt"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >>"$R/idle.txt"
# completeness: statuses, connections, cached tokens, replies
awk '{c+=$5; if($6!=200)bad++} END{print "transfers",NR,"connects",c,"non200",bad+0}' "$R/times.txt"
for e in selfA selfB apr llama; do
  cat "$R"/$e-t2-*.out | jq -sc --arg e $e '{e:$e,n:length,prompt:([.[].usage.prompt_tokens]|unique),cached:([.[]|.timings.cache_n // .usage.prompt_tokens_details.cached_tokens]|unique),content:([.[].choices[0].message.content]|unique)}'
  cat "$R"/$e-t1-*.out | jq -sc --arg e $e '{e:$e,t1:([.[].choices[0].message.content]|unique)}'
done
