#!/usr/bin/env bash
# check_perf_w34.sh -- self-test for scripts/perf_w34.sh (PP-LLAMA-001 §12 rows 16 and 17).
#   W3 open-loop: arrivals are Poisson at lambda = c / service_s (Little's law: median in-flight ~ c).
#   W4 token sweep: fit latency = fixed_s + ms_per_token * n_predict over n in {32,64,128,256}.
# Each case must hold on the real script; a refusal case must exit 1 with a named reason.
# Exit: 0 all cases hold . 1 a case failed . 2 the driver is missing.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
drv="$here/perf_w34.sh"
[ -f "$drv" ] || { echo "FAIL: $drv missing"; exit 2; }
fails=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fails=$((fails + 1)); }

# W3-1: Poisson arrivals at lambda=10 over 2000 draws: mean gap within 5% of 1/lambda, strictly increasing.
t="$(bash "$drv" arrivals 7 10 2000 2>/dev/null)"
if [ -n "$t" ] && echo "$t" | awk 'NR>1{ if($1<=p) bad=1; g+=$1-p } {p=$1} END{ m=g/(NR-1); exit (bad || m<0.095 || m>0.105) ? 1 : 0 }'; then
  ok "W3-1 Poisson arrivals: mean gap 1/lambda, strictly increasing"
else bad "W3-1 Poisson arrivals: mean gap or ordering wrong"; fi

# W3-2: same seed, same schedule (reproducible receipt).
a="$(bash "$drv" arrivals 7 10 50 2>/dev/null)"; b="$(bash "$drv" arrivals 7 10 50 2>/dev/null)"
if [ -n "$a" ] && [ "$a" = "$b" ]; then ok "W3-2 same seed gives the same schedule"; else bad "W3-2 seed not reproducible"; fi

# W3-3: lambda = c / service_s (c=4, service 0.5 s -> 8 req/s).
l="$(bash "$drv" lambda 4 0.5 2>/dev/null)"
if [ "$l" = "8" ] || [ "$l" = "8.000" ]; then ok "W3-3 lambda = c / service_s"; else bad "W3-3 lambda=$l, want 8"; fi

# W3-4: refuse non-positive lambda and zero service time, exit 1 with a named reason.
bash "$drv" lambda 4 0 >/dev/null 2>&1; r1=$?
bash "$drv" arrivals 7 0 10 >/dev/null 2>&1; r2=$?
if [ "$r1" = 1 ] && [ "$r2" = 1 ]; then ok "W3-4 refuses zero service and zero lambda (rc=1)"; else bad "W3-4 rc=$r1/$r2, want 1/1"; fi

# W4-1: exact line recovered: fixed 0.2 s, 0.01 s/token -> fixed_s 0.2000, ms_per_token 10.000.
d="$(mktemp -d "${TMPDIR:-/tmp}/w34.XXXXXX")"; trap 'rm -rf -- "$d"' EXIT
for n in 32 64 128 256; do echo "$n $(awk -v n="$n" 'BEGIN{printf "%.6f", 0.2+0.01*n}')"; done > "$d/line.txt"
f="$(bash "$drv" fit "$d/line.txt" 2>/dev/null)"
if echo "$f" | awk '/^fixed_s/{fx=$2} /^ms_per_token/{ms=$2} END{ exit (fx>0.1999 && fx<0.2001 && ms>9.999 && ms<10.001) ? 0 : 1 }'; then
  ok "W4-1 exact line: fixed_s 0.2, ms_per_token 10"
else bad "W4-1 fit wrong: $(echo "$f" | tr '\n' ' ')"; fi

# W4-2: one distinct n_predict is refused (a slope from one point is not a decomposition), exit 1.
for n in 32 32 32; do echo "$n 0.5"; done > "$d/one.txt"
bash "$drv" fit "$d/one.txt" >/dev/null 2>&1; r=$?
if [ "$r" = 1 ]; then ok "W4-2 one distinct n_predict refused (rc=1)"; else bad "W4-2 rc=$r, want 1"; fi

# W4-3: the sweep set is the spec's {32,64,128,256}; a point outside it is refused.
echo "512 1.0" > "$d/out.txt"; echo "32 0.5" >> "$d/out.txt"; echo "64 0.6" >> "$d/out.txt"
bash "$drv" fit "$d/out.txt" >/dev/null 2>&1; r=$?
if [ "$r" = 1 ]; then ok "W4-3 n_predict outside {32,64,128,256} refused (rc=1)"; else bad "W4-3 rc=$r, want 1"; fi

if [ "$fails" = 0 ]; then echo "PASS: all W3/W4 cases hold"; exit 0; fi
echo "FAIL: $fails case(s) failed"; exit 1
