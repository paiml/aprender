#!/usr/bin/env bash
# perf_w34.sh -- arrival schedule and token-sweep fit for PP-LLAMA-001 §12 rows 16 (W3) and 17 (W4).
#   arrivals SEED LAMBDA N   N Poisson arrival times (s, cumulative) at LAMBDA req/s, reproducible from SEED
#   lambda C SERVICE_S       open-loop rate per host so median in-flight ~ C (Little's law: L = lambda * W)
#   fit FILE                 FILE = "n_predict latency_s" lines; least-squares latency = fixed_s + ms_per_token * n
# Refusals print "REFUSED: <reason>" on stderr and exit 1. Usage errors exit 2. The live HTTP driver is not here.
set -euo pipefail

refuse() { echo "REFUSED: $*" >&2; exit 1; }
usage()  { echo "usage: perf_w34.sh arrivals SEED LAMBDA N | lambda C SERVICE_S | fit FILE" >&2; exit 2; }

num_pos() { awk -v x="$1" 'BEGIN{ exit (x+0 > 0 && x ~ /^[0-9.]+$/) ? 0 : 1 }'; }

cmd="${1:-}"; [ -n "$cmd" ] || usage; shift

case "$cmd" in
  arrivals)
    [ $# -eq 3 ] || usage
    seed="$1"; lam="$2"; n="$3"
    num_pos "$lam" || refuse "lambda must be positive, got '$lam'"
    awk -v s="$seed" -v l="$lam" -v n="$n" 'BEGIN{
      srand(s); t=0
      for(i=0;i<n;i++){ u=rand(); if(u<=0) u=1e-12; t+= -log(u)/l; printf "%.6f\n", t }
    }'
    ;;
  lambda)
    [ $# -eq 2 ] || usage
    c="$1"; svc="$2"
    num_pos "$c" || refuse "concurrency c must be positive, got '$c'"
    num_pos "$svc" || refuse "service_s must be positive, got '$svc'"
    awk -v c="$c" -v s="$svc" 'BEGIN{ printf "%g\n", c / s }'
    ;;
  fit)
    [ $# -eq 1 ] || usage
    file="$1"; [ -r "$file" ] || refuse "cannot read '$file'"
    awk '
      { n=$1; y=$2 }
      n !~ /^(32|64|128|256)$/ { bad=n; exit }
      !(n in seen) { seen[n]=1; distinct++ }
      { cnt++; sx+=n; sy+=y; sxx+=n*n; sxy+=n*y; syy+=y*y }
      END{
        if (bad!="") { printf "REFUSED: n_predict %s is outside {32,64,128,256}\n", bad > "/dev/stderr"; exit 1 }
        if (distinct < 2) { print "REFUSED: fewer than two distinct n_predict values; a slope needs two" > "/dev/stderr"; exit 1 }
        d = cnt*sxx - sx*sx
        slope = (cnt*sxy - sx*sy) / d
        fixed = (sy - slope*sx) / cnt
        ssr = syy - fixed*sy - slope*sxy
        sst = syy - sy*sy/cnt
        r2 = (sst > 0) ? 1 - ssr/sst : 1
        printf "fixed_s %.4f\nms_per_token %.3f\nr2 %.6f\nn %d\n", fixed, slope*1000, r2, cnt
      }' "$file"
    ;;
  *) usage ;;
esac
