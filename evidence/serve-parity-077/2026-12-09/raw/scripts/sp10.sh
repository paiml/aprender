#!/bin/bash
# SP-10: 16 distinct prompts, greedy, 64 tokens; serial (c=1) vs c=4,8,16; 3 repetitions.
. "$(dirname "$0")/lib.sh"; R=$W/raw/sp10; mkdir -p $R
exec 9</tmp/apr-gpu.lock; flock -w 500 9 || { echo LOCKED; exit 2; }
trap stop EXIT
start_apr $R/apr-serve.log 16 200
i=0; while IFS= read -r p && [ $i -lt 16 ]; do i=$((i+1))
  jq -nc --arg c "$p" '{model:"m",messages:[{role:"user",content:$c}],max_tokens:64,temperature:0}' >$R/req-$i.json
  jq -c '.+{logprobs:true,top_logprobs:1}' $R/req-$i.json >$R/lreq-$i.json
done <$W/prompts20.txt
curl -s localhost:$AP/v1/chat/completions -H "$J" -d @$R/req-1.json >$R/warm.json
: >$R/waves.jsonl
wave() { # wave TAG C REQPREFIX
  local off t0 t1 d=$R/$1; mkdir -p $d; off=$(stat -c %s $R/apr-serve.log); t0=${EPOCHREALTIME/./}
  seq 16 | xargs -P $2 -I{} curl -s -o $d/{}.json localhost:$AP/v1/chat/completions -H "$J" -d @$R/$3-{}.json
  t1=${EPOCHREALTIME/./}; tail -c +$((off+1)) $R/apr-serve.log | grep -a 'PMAT-044' >$d.log
  jq -sc --arg t $1 --argjson c $2 --argjson us $((t1-t0)) --arg b "$(grep -aoE 'Batch m=[0-9]+' $d.log | sort | uniq -c | tr -s ' ' | paste -sd';')" '{wave:$t,concurrency:$c,wall_us:$us,completion_tokens:([.[].usage.completion_tokens]|add),agg_tok_s:(([.[].usage.completion_tokens]|add)/($us/1e6)),batches:$b}' $d/*.json | tee -a $R/waves.jsonl
}
for r in 1 2 3; do for c in 1 4 8 16; do wave r$r-c$c $c req; done; done
wave l-c1 1 lreq; wave l-c16 16 lreq
for r in 1 2 3; do for c in 1 4 8 16; do for k in $(seq 16); do
 jq -nc --arg w r$r-c$c --argjson k $k --slurpfile a $R/r1-c1/$k.json --slurpfile b $R/r$r-c$c/$k.json '{wave:$w,k:$k,same:($a[0].choices[0].message.content==$b[0].choices[0].message.content)}'; done; done; done >$R/same.jsonl
jq -sc 'group_by(.wave)|map({w:.[0].wave,same:(map(select(.same))|length),n:length,differ:[.[]|select(.same|not)|.k]})[]' $R/same.jsonl
for k in $(seq 16); do jq -nc --argjson k $k --slurpfile a $R/l-c1/$k.json --slurpfile b $R/l-c16/$k.json '[$k,[$a[0].choices[0].logprobs.content[].token_id]==[$b[0].choices[0].logprobs.content[].token_id]]'; done | tee $R/ids.jsonl
curl -s localhost:$AP/health
