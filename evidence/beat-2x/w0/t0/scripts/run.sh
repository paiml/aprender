#!/bin/bash
# usage: run.sh MODE TAG   MODE = apr | llama | llama-default  (traced: three two-turn chats on one server)
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd "$W" || exit 1
A=$W/bin/apr-aarch64-unknown-linux-gnu-cuda/apr M=$W/Qwen3.5-4B-Q4_K_M.gguf LS=$HOME/.local/bin/llama-server
MODE=$1 TAG=$2 R=$W/raw/$2; mkdir -p "$R"
mkdir -p /run/lock/fleet-gpu; exec 8>/run/lock/fleet-gpu/gpu.lock; flock -n 8 || { echo LOCKED-fleet; exit 3; }
exec 9>/tmp/apr-gpu.lock; flock -n 9 || { echo LOCKED-apr; exit 3; }
{ date -u +%FT%TZ; nvidia-smi --query-gpu=name,utilization.gpu,driver_version --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; uptime; } > "$R/idle.txt"
T=(nsys profile --trace=cuda-sw --cuda-graph-trace=node --sample=none --cpuctxsw=none --cuda-flush-interval=100 -o "$R/trace")
case $MODE in
  apr) P=18570; CMD=(env CUDA_MAX_BATCH=1 CUDA_BATCH_WINDOW_MS=0 "${T[@]}" "$A" serve run "$M" --port $P --gpu-layers all) ;;
  llama) P=18571; CMD=("${T[@]}" "$LS" -m "$M" -ngl 99 -c 4096 -np 1 --port $P --metrics -b 4096 -ub 4096 -lv 4) ;;
  llama-default) P=18571; CMD=("${T[@]}" "$LS" -m "$M" -ngl 99 -c 4096 -np 1 --port $P --metrics -lv 4) ;;
esac
curl -s -m 2 localhost:$P/health >/dev/null && { echo "port $P busy"; exit 3; }
timeout -s KILL 300 "${CMD[@]}" >"$R/server.log" 2>&1 8>&- 9>&- &
TP=$!; echo "$TP" > "$R/pid"
curl -sf -m 100 -o /dev/null --retry 90 --retry-delay 1 --retry-all-errors localhost:$P/health || echo "NO HEALTH"
H='content-type: application/json'
filler() { local s="Session $1. Remember this list." i; for ((i=0;i<1000;i++)); do s+=" alpha"; done; echo "$s Summarize the list in one sentence."; }
for i in 1 2 3; do
  u=$(filler $((4000+i*41)))
  jq -nc --arg u "$u" '{model:"Qwen3.5-4B-Q4_K_M",messages:[{role:"user",content:$u}],max_tokens:32,temperature:0,stream:false,chat_template_kwargs:{enable_thinking:false}}' >"$R/t1-$i.req"
  curl -s -m 60 localhost:$P/v1/chat/completions -H "$H" -d @"$R/t1-$i.req" >"$R/t1-$i.out"
  rep=$(jq -r '.choices[0].message.content // empty' "$R/t1-$i.out")
  jq -nc --arg u "$u" --arg a "$rep" '{model:"Qwen3.5-4B-Q4_K_M",messages:[{role:"user",content:$u},{role:"assistant",content:$a},{role:"user",content:"Now say it in three words."}],max_tokens:1,temperature:0,stream:false,chat_template_kwargs:{enable_thinking:false}}' >"$R/t2-$i.req"
  sleep 2
  m0=$(curl -s -m 10 localhost:$P/metrics | grep '^llamacpp:n_decode_total' | awk '{print $2}')
  off=$(stat -c %s "$R/server.log"); b=$(date +%s%N)
  curl -s -m 60 localhost:$P/v1/chat/completions -H "$H" -d @"$R/t2-$i.req" >"$R/t2-$i.out"
  e=$(date +%s%N); sleep 2
  m1=$(curl -s -m 10 localhost:$P/metrics | grep '^llamacpp:n_decode_total' | awk '{print $2}')
  tail -c +$((off+1)) "$R/server.log" >"$R/t2-$i.log"
  echo "$i $b $e ${m0:-na} ${m1:-na}" >>"$R/borders.txt"
  jq -c '{usage,timings,content:.choices[0].message.content}' "$R/t2-$i.out"
  jq -c '{usage,content:.choices[0].message.content}' "$R/t1-$i.out"
done
# the server is the leaf below our own timeout -> nsys
p=$TP; while c=$(pgrep -P "$p" | head -1); [ -n "$c" ]; do p=$c; echo "$p $(ps -o comm= -p "$p")" >>"$R/tree"; done
S=$(ss -ltnpH "sport = :$P" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
q=$S; while [ -n "$q" ] && [ "$q" != "$TP" ] && [ "$q" -gt 1 ]; do q=$(ps -o ppid= -p "$q" | tr -d ' '); done
if [ "$q" = "$TP" ]; then echo "stop server $S"; kill -INT "$S"; else echo "server pid $S not ours"; fi
wait "$TP"; echo "nsys rc=$?"
ls -la "$R"
