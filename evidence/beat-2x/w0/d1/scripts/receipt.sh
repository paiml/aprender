#!/usr/bin/env bash
# usage (from the d1 folder): receipt.sh <worktree>  : writes the public copy under evidence/beat-2x/w0/d1/
set -euo pipefail
out=$1/evidence/beat-2x/w0/d1; mkdir -p "$out/scripts" "$out/trace" "$out/speed-raw"
clean() { sed -e "s#$HOME/models/#<models>/#g" -e "s#$HOME/#<home>/#g" -e "s#$PWD/#./#g" "$1" > "$2"; }
for f in parity-{1.5b-default-a,1.5b-mwv-a,7b-default-a,1.5b-default-b,1.5b-mwv-b}.json; do clean "$f" "$out/$f"; done
clean parity-7b-mwv-a.stderr "$out/parity-7b-mwv-a.partial.log"
for f in flips.csv speed.csv text-a.txt text-b.txt pp-llama-10.md; do clean "$f" "$out/$f"; done
for f in scripts/*.sh; do clean "$f" "$out/$f"; done
for f in trace/*.kernels.csv; do clean "$f" "$out/$f"; done
for f in speed/raw/*.json; do clean "$f" "$out/speed-raw/$(basename "$f")"; done
acc=$(for f in "$out"/parity-*.json; do sed -n '/^{/,$p' "$f" | jq -c --arg r "$(basename "$f" .json)" '(.metrics|min_by(.cosine_similarity)) as $m|{run:$r,positions:(.metrics|length),min_cosine:$m.cosine_similarity,min_at:$m.position,below_0_95:([.metrics[]|select(.cosine_similarity<0.95)]|length),flips:([.metrics[]|select(.cpu_argmax!=.gpu_argmax)]|length),exit_code:0}'; done | jq -s .)
h=$(sed -e "s#$HOME/models/##" -e 's#bin/apr-[^/]*/#release:#' -e 's#bin/#release:#' hashes.txt | jq -R 'split("  ")|{file:.[1],sha256:.[0]}' | jq -s .)
sp=$(bash scripts/boot.sh speed.csv | jq -R . | jq -s .)
jq -n --argjson acc "$acc" --argjson h "$h" --argjson sp "$sp" '{row:"2X-D1",issue:"paiml/aprender#9770",date:"2026-12-23",host:"RTX 4090 host",gpu:"NVIDIA GeForce RTX 4090, sm_89",driver:"580.119.02",
 apr:"apr 0.82.0 (fe07cacdf8), nightly release asset, contains 1454327949 (#9712)",
 verdict:"(b) the default misses a criterion (top-token flips) and the control passes",
 kernel_proof:{default:"hw_dp4a_q4k_gemv + fused_gate_up_swiglu_hw_dp4a_q4k_gemv; 49 modules preloaded",MWV_Q4K_1:"mwv_q4k_gemv + fused_swiglu; 44 modules preloaded",source:"trace/*.kernels.csv (nsys, short prompt, no rate taken)",note:"MWV_Q4K=1 switches Q4_K only; Q6_K stays on hw_dp4a_q6k_gemv in both modes"},
 accuracy:$acc,
 control_7b_partial:{run:"parity-7b-mwv-a",positions:651,of:766,flips:5,default_flips_on_same_positions:6,min_cosine:0.997954,below_0_95:0,why:"killed at the 540 s time limit; counted from the printed table"},
 flip_margins:"not in the program output",
 speed:{rate:"tok_per_sec of apr run --json (writing), 128 tokens, greedy",bootstrap:$sp,status:"not decided: host not quiet, CV above 5%, self-race interval wide",token_ids:"the two modes part at written token index 11 (1.5B)"},
 load_note:"1-minute load 10 to 74 from other builds; desktop and one foreign compute process (about 500 MiB) kept their place",
 incidents:["7B control first run: out of GPU memory because two 7B runs of this row overlapped; thrown away","first text-b runs: panic on a text cut inside a UTF-8 character; thrown away"],
 hashes:$h,
 commands:["apr parity <model> --prompt \"$(cat text-X.txt)\" --json -v   (control: MWV_Q4K=1)","apr run <model> <prompt> -n 128 --json"]}' > "$out/receipt.json"
cat > "$out/README.md" <<'R'
# 2X-D1: DP4A Q4_K default against MWV_Q4K=1, RTX 4090 host

Verdict: the default misses the row's flip criterion and the control passes.

| Text and model | positions | flips default | flips control |
|---|---|---|---|
| 1.5B, text a | 766 | 5 | 2 |
| 1.5B, text b | 563 | 5 | 3 |
| 7B, text a | 651 compared | 6 | 5 |

No position is below cosine 0.95 in either mode. Speed is not decided (noisy host), see speed.csv.
Files: receipt.json, parity-*.json, flips.csv, speed.csv, speed-raw/, trace/, scripts/, pp-llama-10.md (proposal).
Home and model paths are replaced by placeholders; nothing else is changed.
R
jq . "$out/receipt.json" >/dev/null
