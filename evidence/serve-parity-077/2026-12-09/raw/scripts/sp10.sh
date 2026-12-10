#!/bin/bash
# SP-10: 16 distinct prompts, greedy, 64 tokens; serial (c=1) vs c=4,8,16; 3 repetitions.
# CORRECTED AFTER THE RUN (PR #8393 review): see corrected-after-run.json. This is not the text that ran.
. "$(dirname "$0")/lib.sh"; R=$W/raw/sp10; mkdir -p $R
exec 9</tmp/apr-gpu.lock; flock -w 500 9 || { echo LOCKED; exit 2; }
trap stop EXIT
start_apr $R/apr-serve.log 16 200 || nm "apr serve did not start"
i=0; while IFS= read -r p && [ $i -lt 16 ]; do i=$((i+1))
  jq -nc --arg c "$p" '{model:"m",messages:[{role:"user",content:$c}],max_tokens:64,temperature:0}' >$R/req-$i.json
  jq -c '.+{logprobs:true,top_logprobs:1}' $R/req-$i.json >$R/lreq-$i.json
done <$W/prompts20.txt
curl -s "localhost:$AP/v1/chat/completions" -H "$J" -d @"$R/req-1.json" >"$R/warm.json"
: >$R/waves.jsonl
wave() { # wave TAG C REQPREFIX
  local off t0 t1 d=$R/$1; mkdir -p $d; rm -f "${d:?}"/*.json; off=$(stat -c %s $R/apr-serve.log); t0=${EPOCHREALTIME/./}
  seq 16 | xargs -P $2 -I{} curl -s -o $d/{}.json localhost:$AP/v1/chat/completions -H "$J" -d @$R/$3-{}.json
  t1=${EPOCHREALTIME/./}; tail -c +$((off+1)) $R/apr-serve.log | grep -a 'PMAT-044' >$d.log
  jq -sc --arg t $1 --argjson c $2 --argjson us $((t1-t0)) --arg b "$(grep -aoE 'Batch m=[0-9]+' $d.log | sort | uniq -c | tr -s ' ' | paste -sd';')" '([.[].usage.completion_tokens]|if length==16 and all(.[]; type=="number" and . > 0) then add else "not_measured" end) as $ct | {wave:$t,concurrency:$c,wall_us:$us,completion_tokens:$ct,agg_tok_s:(if ($ct|type)=="number" then $ct/($us/1e6) else $ct end),batches:$b}' $d/*.json | tee -a $R/waves.jsonl
}
for r in 1 2 3; do for c in 1 4 8 16; do wave r$r-c$c $c req; done; done
wave l-c1 1 lreq; wave l-c16 16 lreq
# batched waves only, each against the serial wave of the first repetition: 3 x 3 x 16 = 144 comparisons
for r in 1 2 3; do for c in 4 8 16; do for k in $(seq 16); do
 jq -nc --arg w r$r-c$c --argjson k $k --argjson same "$(same_text $R/r1-c1/$k.json $R/r$r-c$c/$k.json)" '{wave:$w,k:$k,same:$same}'; done; done; done >$R/same.jsonl
jq -sc 'group_by(.wave)|map({w:.[0].wave,same:(map(select(.same==true))|length),n:length,differ:[.[]|select(.same!=true)|.k]})[]' $R/same.jsonl
for k in $(seq 16); do
  jq -nc --argjson k $k --slurpfile a $R/l-c1/$k.json --slurpfile b $R/l-c16/$k.json \
    '[$a[0],$b[0]]|map([.choices[0].logprobs.content[]?.token_id])|[$k,(if all(.[]; length>0 and all(.[]; type=="number")) then .[0]==.[1] else "not_measured" end)]'
done | tee $R/ids.jsonl
curl -s "localhost:$AP/health"
jq -se 'length==14 and all(.[]; (.completion_tokens|type)=="number")' $R/waves.jsonl >/dev/null || nm "sp10: a wave has a failed request"
jq -se 'all(.[]; .concurrency==1 or (.batches|test("m=([2-9]|1[0-6])")))' $R/waves.jsonl >/dev/null || nm "sp10: a concurrent wave formed no batch"
jq -se 'length==144 and all(.[]; (.same|type)=="boolean")' $R/same.jsonl >/dev/null || nm "sp10: a text comparison has no reply on one side"
jq -se 'length==16 and all(.[]; (.[1]|type)=="boolean")' $R/ids.jsonl >/dev/null || nm "sp10: an id comparison has no ids on one side"
