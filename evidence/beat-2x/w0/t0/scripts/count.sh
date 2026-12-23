#!/bin/bash
# per traced run: session start, kernels inside each turn-2 window, launch counts
set -uo pipefail
cd "$(dirname "$0")/raw" || exit 1
for r in "$@"; do
  s=$(sqlite3 "$r/trace.sqlite" 'select utcEpochNs from TARGET_INFO_SESSION_START_TIME limit 1')
  echo "== $r session_start_ns=$s"
  : >"$r/kern.tsv"
  while read -r i b e m0 m1; do
    # CSV: Start,Duration,...; Name is field 21 onward (quoted names may hold commas); GrdX set => kernel
    timeout 60 awk -F, -v s="$s" -v b="$b" -v e="$e" -v i="$i" 'NR>1 && $4!="" && $1 ~ /^[0-9]+$/ { if ($1+0 >= b-s && $1+0 <= e-s) { n=$21; for(k=22;k<=NF;k++) n=n "," $k; gsub(/"/,"",n); print i "\t" $1 "\t" $2 "\t" n "\t" $1-(b-s) } }' "$r/gpu.csv" >>"$r/kern.tsv"
    echo "run $i decode_total $m0 -> $m1 wall_us $(( (e-b)/1000 ))"
  done <"$r/borders.txt"
  awk -F'\t' '{n=$4; sub(/[(<].*/,"",n); c[$1 "\t" n]++; t[$1 "\t" n]+=$3} END{for(k in c) print k "\t" c[k] "\t" t[k]/1000}' "$r/kern.tsv" | sort -t$'\t' -k1,1n -k3,3nr >"$r/bykernel.tsv"
  awk -F'\t' '$1==1' "$r/bykernel.tsv"
  grep -E 'gdn|gated' "$r/bykernel.tsv"
done
