#!/bin/bash
# SP-13 (chat keys, tags), SP-14 (embeddings), SP-11 (turn-2 prefix).
# CORRECTED AFTER THE RUN (PR #8393 review): see corrected-after-run.json. This is not the text that ran.
. "$(dirname "$0")/lib.sh"; R=$W/raw/sp1x; mkdir -p $R
exec 9</tmp/apr-gpu.lock; flock -n 9 || { echo LOCKED; exit 2; }
trap stop EXIT
{ start_apr $R/apr-serve.log 1 0 && start_ollama $R/ollama-serve.log &&
  start_llama $R/llama-embed.log --embedding --pooling mean; } || nm "a server did not start"
jq -nc '{model:"sp077",messages:[{role:"user",content:"What is the capital of France?"}],stream:false,think:false,options:{temperature:0,num_predict:16,num_ctx:4096}}' >$R/chat.req
for i in 1 2 3; do
 curl -s "localhost:$AP/api/chat" -H "$J" -d @"$R/chat.req" >"$R/chat-apr-$i.json"
 curl -s "localhost:$OP/api/chat" -d @"$R/chat.req" >"$R/chat-ollama-$i.json"
 curl -s "localhost:$AP/api/tags" >"$R/tags-apr-$i.json"; curl -s "localhost:$OP/api/tags" >"$R/tags-ollama-$i.json"
 jq -nc '{model:"sp077",input:"The quick brown fox jumps over the lazy dog."}' >$R/emb.req
 curl -s -w '%{http_code}' -o "$R/emb-apr-$i.json" "localhost:$AP/v1/embeddings" -H "$J" -d @"$R/emb.req" >"$R/emb-apr-$i.status"
 curl -s -w '%{http_code}' -o "$R/emb-llama-$i.json" "localhost:$LP/v1/embeddings" -H "$J" -d @"$R/emb.req" >"$R/emb-llama-$i.status"
done
# two failed replies would have equal keys and equal (null) tags: there must be replies to compare
for e in apr ollama; do
  jq -se 'length==3 and all(.[]; (.message.content|type)=="string")' $R/chat-$e-*.json >/dev/null || nm "sp13: $e gave no /api/chat reply"
  jq -se 'length==3 and all(.[]; (.models[0].details.quantization_level|type)=="string")' $R/tags-$e-*.json >/dev/null || nm "sp13: $e gave no /api/tags reply"
done
jq -c keys $R/chat-apr-1.json $R/chat-ollama-1.json; jq -c '.models[0].details' $R/tags-*-1.json; cat $R/emb-apr-1.json $R/emb-*.status; echo; jq -c '[.data[0].embedding|length,(map(.*.)|add)]' $R/emb-llama-1.json
filler() { local s="Session $1. Remember this list." i; for ((i=0;i<1000;i++)); do s+=" alpha"; done; echo "$s Summarize the list in one sentence."; }
: >$R/sp11.jsonl
for i in 1 2 3 4 5; do
  u=$(filler $((4000+i*41)))
  jq -nc --arg u "$u" '{model:"m",messages:[{role:"user",content:$u}],max_tokens:32,temperature:0,stream:true}' >$R/t1.req
  off=$(stat -c %s $R/apr-serve.log); read -r t1 _ _ < <(stream localhost:$AP/v1/chat/completions $R/t1.req $R/t1-$i.out)
  tail -c +$((off+1)) $R/apr-serve.log >$R/t1-$i.log
  rep=$(grep -a '^data: {' $R/t1-$i.out | cut -c7- | jq -rj '.choices[0].delta.content // empty')
  jq -nc --arg u "$u" --arg a "$rep" '{model:"m",messages:[{role:"user",content:$u},{role:"assistant",content:$a},{role:"user",content:"Now say it in three words."}],max_tokens:32,temperature:0,stream:true}' >$R/t2.req
  off=$(stat -c %s $R/apr-serve.log); : >$R/t2-$i.out; t2=not_measured   # no turn 2 without a turn 1
  [ "$t1" = not_measured ] || read -r t2 _ _ < <(stream localhost:$AP/v1/chat/completions $R/t2.req $R/t2-$i.out)
  tail -c +$((off+1)) $R/apr-serve.log >$R/t2-$i.log
  jq -nc --argjson i $i --argjson t "$(ttft_fields "$t1" "$t2")" --arg l1 "$(grep -a qwen35 $R/t1-$i.log)" --arg l2 "$(grep -a qwen35 $R/t2-$i.log)" '{run:$i}+$t+{log_turn1:$l1,log_turn2:$l2}' | tee -a $R/sp11.jsonl
done
tail -c 900 $R/t2-5.out
jq -se 'length==5 and all(.[]; (.ratio|type)=="number")' $R/sp11.jsonl >/dev/null || nm "sp11: a turn failed or is missing"
stop
# control: is /v1/embeddings available on the CPU backend?
CUDA_MAX_BATCH=1 CUDA_BATCH_WINDOW_MS=0 timeout -s KILL 120 $A serve run $M --port $AP --backend cpu >$R/apr-cpu.log 2>&1 9>&- & PIDS+=($!); up localhost:$AP/health
curl -s -m 60 -w '\n%{http_code}\n' "localhost:$AP/v1/embeddings" -H "$J" -d @"$R/emb.req" | cut -c1-300 | tee "$R/emb-apr-cpu.txt"
