#!/bin/bash
# P0 (gx10, Qwen3-0.6B Q4_K_M) then SP-02 (20 prompts, greedy: serve ids vs run ids), Qwen3.5-4B.
# CORRECTED AFTER THE RUN (PR #8393 review): see corrected-after-run.json. This is not the text that ran.
. "$(dirname "$0")/lib.sh"; R=$W/raw/sp02; Q=$W/raw/p0; mkdir -p $R $Q
exec 9</tmp/apr-gpu.lock; flock -n 9 || { echo LOCKED; exit 2; }
trap stop EXIT
start_apr $Q/apr-serve.log 1 0 $P0 || nm "apr serve did not start"
curl -s "localhost:$AP/health" >"$Q/health-before.json"
for i in 1 2 3; do jq -nc '{model:"m",messages:[{role:"user",content:"What is the capital of France?"}],max_tokens:32,temperature:0}' | curl -s "localhost:$AP/v1/chat/completions" -H "$J" -d @- >"$Q/chat-$i.json"; done
curl -s "localhost:$AP/health" >"$Q/health-after.json"; curl -s "localhost:$AP/v1/effective-config" >"$Q/effective-config.json"
stop
: >$Q/parity.rc
for i in 1 2 3; do timeout -s KILL 200 $A parity $P0 --json --assert >$Q/parity-$i.json 2>$Q/parity-$i.err; echo "parity $i rc=$?" | tee -a $Q/parity.rc; done
start_apr $R/apr-serve.log 1 0 || nm "apr serve did not start"
i=0; while IFS= read -r p; do i=$((i+1))
  jq -nc --arg c "$p" '{model:"m",messages:[{role:"user",content:$c}],max_tokens:64,temperature:0,logprobs:true,top_logprobs:1}' | curl -s "localhost:$AP/v1/chat/completions" -H "$J" -d @- >"$R/serve-$i.json"
done <$W/prompts20.txt
stop
i=0; while IFS= read -r p <&3; do i=$((i+1))
  timeout -s KILL 120 $A run $M "$p" -n 64 --chat --gpu --format json >$R/run-$i.json 2>$R/run-$i.err </dev/null
done 3<$W/prompts20.txt
jq -c '[.usage.completion_tokens,(.choices[0].logprobs.content|length),.choices[0].finish_reason]' $R/serve-1.json
for k in $(seq 1 $i); do jq -nc --slurpfile s $R/serve-$k.json --slurpfile r $R/run-$k.json --argjson k $k '{k:$k, serve_ids:[$s[0].choices[0].logprobs.content[]?.token_id], run_ids:$r[0].tokens, serve_text:$s[0].choices[0].message.content, run_text:$r[0].text, serve_prompt:$s[0].usage.prompt_tokens, run_prompt:$r[0].prompt_tokens, ct:$s[0].usage.completion_tokens}'; done >$R/pairs.jsonl
jq -c '[.k,.serve_ids==.run_ids,.serve_text==.run_text,(.serve_ids|length),(.run_ids|length),.ct,.serve_prompt,.run_prompt]' $R/pairs.jsonl
cat $Q/health-*.json; jq -c '[.used_gpu,.choices[0].message.content]' $Q/chat-*.json; jq -c '[.metrics[].cosine_similarity]|min' $Q/parity-*.json
# two empty id lists are equal; that is a failed pair, not an equal one
jq -se 'length==20 and all(.[]; (.serve_ids|length)>0 and (.run_ids|length)>0)' $R/pairs.jsonl >/dev/null || nm "sp02: a pair failed or is missing"
