# shellcheck shell=bash
# sourced: shared settings and helpers of the serve-parity-077 gx10 run.
# CORRECTED AFTER THE RUN (PR #8393 review): see corrected-after-run.json. This is not the text that ran.
W=${W:-/home/noah/w6570}
A=$W/target/release/apr
M=$W/Qwen3.5-4B-Q4_K_M.gguf
P0=$W/Qwen3-0.6B-Q4_K_M.gguf
LS=/home/noah/src/llama.cpp-b13119/build/bin/llama-server
OL=/home/noah/.local/ollama/bin/ollama
AP=18570 LP=18571 OP=18572
export HOME=$W/home
J='content-type: application/json'
mkdir -p "$HOME" "$W/raw"
PIDS=()
up() { # up URL : wait for the server without a poll loop of our own
  curl -sf -o /dev/null --retry 150 --retry-delay 1 --retry-all-errors "$1"
}
stop() { local p; for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; done; PIDS=(); }
start_apr() { # start_apr LOG MAX_BATCH WINDOW_MS MODEL
  CUDA_MAX_BATCH=$2 CUDA_BATCH_WINDOW_MS=$3 timeout -s KILL 1500 "$A" serve run "${4:-$M}" --port $AP --gpu-layers all >"$1" 2>&1 9>&- &
  PIDS+=($!); up localhost:$AP/health
}
start_llama() { # start_llama LOG extra...
  local l=$1; shift
  timeout -s KILL 1500 "$LS" -m "$M" -ngl 99 -c 4096 -np 1 --port $LP "$@" >"$l" 2>&1 9>&- &
  PIDS+=($!); up localhost:$LP/health
}
start_ollama() {
  OLLAMA_HOST=127.0.0.1:$OP OLLAMA_MODELS=$W/ollama OLLAMA_KEEP_ALIVE=60m OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 timeout -s KILL 1500 "$OL" serve >"$1" 2>&1 9>&- &
  PIDS+=($!); up localhost:$OP/api/version
}
# exit 2 is NOT_MEASURED in contracts/serve-parity-077-v1.yaml (cell_verdict)
nm() { echo "NOT_MEASURED: $*" >&2; exit 2; }
# stream URL BODYFILE OUTFILE -> "ttft_us decode_us chunks"   (client clock, bash EPOCHREALTIME)
# A refused, failed or cut request, or one with no content chunk, has no time:
# it prints "not_measured not_measured N" and returns 1. It never prints a 0 TTFT.
stream() {
  local t0 t1='' t2='' n=0 line t rc
  t0=${EPOCHREALTIME/./}
  : >"$3"
  while IFS= read -r line; do
    t=${EPOCHREALTIME/./}
    printf '%s\n' "$line" >>"$3"
    case $line in
      *'"content":""'*|*'"response":""'*) ;;
      *'"content":"'*|*'"response":"'*) n=$((n+1)); [ -n "$t1" ] || t1=$t; t2=$t ;;
    esac
  done < <(curl -sfN "$1" -H "$J" -d @"$2")
  wait $!; rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$t1" ]; then echo "not_measured not_measured $n"; return 1; fi
  echo "$(( t1 - t0 )) $(( t2 - t1 )) $n"
}
# ttft_fields TTFT1 TTFT2 -> {ttft_turn1_us, ttft_turn2_us, ratio}. Either time missing makes the ratio
# the STRING "not_measured": jq sorts null below every number, so a null ratio would satisfy "<= 0.5".
ttft_fields() {
  jq -nc --arg a "$1" --arg b "$2" 'def us: (tonumber? // "not_measured") | if type=="number" and . <= 0 then "not_measured" else . end;
    ($a|us) as $x | ($b|us) as $y
    | {ttft_turn1_us:$x, ttft_turn2_us:$y, ratio:(if ($x|type)=="number" and ($y|type)=="number" then $y/$x else "not_measured" end)}'
}
# same_text FILE FILE -> true | false | "not_measured". Two failed replies are null==null; that is not "same".
same_text() {
  jq -nc --slurpfile a "$1" --slurpfile b "$2" '[$a[0],$b[0]] | map(.choices[0].message.content?)
    | if length==2 and all(.[]; type=="string" and length>0) then .[0]==.[1] else "not_measured" end' 2>/dev/null \
    || echo '"not_measured"'
}
