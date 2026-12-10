#!/bin/bash
# SP-00: tg128 and pp512, three engines on ONE GGUF, n=5 interleaved, client-side clock.
# CORRECTED AFTER THE RUN (PR #8393 review): see corrected-after-run.json. This is not the text that ran.
. "$(dirname "$0")/lib.sh"; R=$W/raw/sp00; mkdir -p $R
exec 9</tmp/apr-gpu.lock; flock -n 9 || { echo LOCKED; exit 2; }
trap stop EXIT
{ start_apr $R/apr-serve.log 1 0 && start_llama $R/llama-server.log && start_ollama $R/ollama-serve.log; } || nm "a server did not start"
[ -d $W/ollama/manifests ] || { echo "FROM $M" >$W/Modelfile; OLLAMA_HOST=127.0.0.1:$OP $OL create sp077 -f $W/Modelfile >$R/ollama-create.log 2>&1; }
chatbody() { jq -nc --arg c "$1" --argjson n "$2" '{model:"m",messages:[{role:"user",content:$c}],max_tokens:$n,temperature:0,stream:true}'; }
rawof() { jq -nc --arg c "$1" '{model:"m",messages:[{role:"user",content:$c}]}' | curl -s "localhost:$AP/v1/chat/prompt-ids" -H "$J" -d @-; }
req() { # req ENGINE CONTENT N OUT
  local e=$1 c=$2 n=$3 o=$4
  rawof "$c" >$o.ids
  case $e in
    apr) chatbody "$c" $n >$o.req; u=localhost:$AP/v1/chat/completions ;;
    llama) jq -c --argjson n $n '{prompt:.prompt,n_predict:$n,temperature:0,cache_prompt:false,stream:true}' $o.ids >$o.req; u=localhost:$LP/completion ;;
    ollama) jq -c --argjson n $n '{model:"sp077",raw:true,prompt:.prompt,stream:true,options:{num_predict:$n,temperature:0,seed:0,repeat_penalty:1.0,num_ctx:4096}}' $o.ids >$o.req; u=localhost:$OP/api/generate ;;
  esac
  read -r ttft dec n2 < <(stream $u $o.req $o.out)
  # one chunk for a many-token request has no decode interval (a rate over 0 us)
  if [ "$n" -gt 1 ] && [ "$n2" -lt 2 ]; then dec=not_measured; fi
  # the engine's own timing block, last line that has one
  own=$(grep -aE '"timings"|"eval_duration"' $o.out | tail -n1); own=${own#data: }
  [ -n "$own" ] || own=null
  jq -nc --arg e $e --arg t "$ttft" --arg d "$dec" --argjson c $n2 --argjson p "$(jq .num_tokens $o.ids)" --argjson own "$own" \
   'def us: (tonumber? // "not_measured");
    {engine:$e,prompt_tokens_templated:$p,ttft_us:($t|us),decode_us:($d|us),content_chunks:$c,
     engine_own: (if $own==null then null elif $own.timings then $own.timings else ($own|{prompt_eval_count,prompt_eval_duration,eval_count,eval_duration,done_reason}) end),
     finish:(if $own==null then null else ($own.choices[0].finish_reason? // $own.stop_type? // $own.done_reason?) end)}'
}
essay() { echo "Run $1. Write a very long and detailed essay about the history of computing, from the abacus to today."; }
filler() { local s="Run $1. Reply with one word." i; for ((i=0;i<$2;i++)); do s+=" alpha"; done; echo "$s"; }
base=$(rawof "$(filler 1234 0)" | jq .num_tokens); k=$((512-base)); got=$(rawof "$(filler 1234 $k)" | jq .num_tokens)
echo "pp512: base=$base filler=$k got=$got" | tee $R/pp512-size.txt
[ "$got" = 512 ] || nm "the pp512 prompt is not 512 tokens"
for e in apr llama ollama; do req $e "$(essay 9999)" 32 $R/warm-$e >$R/warm-$e.json; req $e "$(filler 9998 $k)" 1 $R/warmpp-$e >$R/warmpp-$e.json; done
: >$R/runs.jsonl
orders=("apr llama ollama" "llama ollama apr" "ollama apr llama" "apr ollama llama" "llama apr ollama")
for i in 1 2 3 4 5; do
  nonce=$((1000 + i*37))
  for m in tg128 pp512; do for e in ${orders[$((i-1))]}; do
    if [ $m = tg128 ]; then c=$(essay $nonce); n=128; else c=$(filler $((nonce+3000)) $k); n=1; fi
    req $e "$c" $n $R/$m-$i-$e | jq -c --arg m $m --argjson i $i '{metric:$m,run:$i}+.' | tee -a $R/runs.jsonl
  done; done
done
curl -s "localhost:$AP/health" >"$R/apr-health-after.json"
curl -s "localhost:$AP/v1/effective-config" >"$R/apr-effective-config.json"
curl -s "localhost:$OP/api/ps" >"$R/ollama-ps.json"
jq -se 'length==30 and all(.[]; (.ttft_us|type)=="number" and (.decode_us|type)=="number")' $R/runs.jsonl >/dev/null || nm "sp00: a run failed or is missing"
