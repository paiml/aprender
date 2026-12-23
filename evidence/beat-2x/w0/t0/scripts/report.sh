#!/bin/bash
# usage: report.sh RAWDIR OUTDIR : kernels.csv, reads.tsv and turn2.svg from the traced runs (raw/apr3, raw/llama2, raw/lld2)
set -euo pipefail
raw=$1 out=$2
echo "engine,run,kernel,launches_in_turn2,total_time_us" >"$out/kernels.csv"
: >"$out/reads.tsv"
for pair in apr3:apr llama2:llama.cpp lld2:llama.cpp-default-batch; do
  d=${pair%%:*} e=${pair#*:}
  awk -F'\t' '{n=$4; sub(/^void /,"",n); sub(/[<(].*/,"",n); k=$1","n; c[k]++; t[k]+=$3} END{for(k in c) printf "%s,%d,%.1f\n",k,c[k],t[k]/1000}' "$raw/$d/kern.tsv" |
    sort -t, -k1,1n -k4,4nr -k2,2 | sed "s/^/$e,/" >>"$out/kernels.csv"
  # one read = 24 launches of the recurrent kernel; the border between two reads is the widest idle gap between them
  sort -t$'\t' -k1,1n -k5,5n "$raw/$d/kern.tsv" | awk -F'\t' -v e="$e" '
    function flush(   i,j,m,nr,first,last,from,best,g,end,cut){ if(!N) return
      m=0; for(i=1;i<=N;i++) if(name[i] ~ /gdn_delta_rule_chunk_scan|gated_delta_net_cuda|gdn_single/) rec[++m]=i
      nr=int(m/24); from=1
      for(j=1;j<=nr;j++){ if(j==nr) cut=N; else { best=-1; end=0
            for(i=from;i<rec[j*24+1];i++){ if(st[i]+du[i]>end) end=st[i]+du[i]; if(i>=rec[j*24]){ g=st[i+1]-end; if(g>best){best=g;cut=i} } } }
        last=0; for(i=from;i<=cut;i++) if(st[i]+du[i]>last) last=st[i]+du[i]
        printf "%s\t%d\t%d\t%.3f\t%.3f\t%d\n",e,run,j,st[from]/1e6,last/1e6,m
        from=cut+1 }
      N=0 }
    { if($1!=run){flush(); run=$1} N++; st[N]=$5; du[N]=$3; name[N]=$4 } END{flush()}' >>"$out/reads.tsv"
done
# picture: run 1 of each engine with the flags of the count
awk -F'\t' '$2==1 && $1!="llama.cpp-default-batch"{n++; E[n]=$1; J[n]=$3; A[n]=$4; B[n]=$5; if($5>max)max=$5}
END{ W=900; L=90; X=(W-L-20)/(int(max/20+1)*20)
  printf "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"200\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%%\" height=\"100%%\" fill=\"white\"/>\n",W
  print "<text x=\"10\" y=\"20\" font-size=\"14\">Turn 2 of a two-turn chat, Qwen3.5-4B Q4_K_M, one box per model read</text>"
  print "<text x=\"10\" y=\"64\">apr</text><text x=\"10\" y=\"114\">llama.cpp</text>"
  for(i=1;i<=n;i++){ y=(E[i]=="apr")?45:95; x=L+A[i]*X; w=(B[i]-A[i])*X
    printf "<rect x=\"%.1f\" y=\"%d\" width=\"%.1f\" height=\"30\" fill=\"%s\" stroke=\"black\"/>\n",x,y,w,(E[i]=="apr")?"#f4a261":"#8ab6d6"
    printf "<text x=\"%.1f\" y=\"%d\" text-anchor=\"middle\">read %d: %.1f ms</text>\n",x+w/2,y+44,J[i],B[i]-A[i] }
  for(t=0;t<=int(max/20+1)*20;t+=20){ printf "<line x1=\"%.1f\" y1=\"150\" x2=\"%.1f\" y2=\"156\" stroke=\"black\"/><text x=\"%.1f\" y=\"168\" text-anchor=\"middle\">%d</text>\n",L+t*X,L+t*X,L+t*X,t }
  printf "<line x1=\"%d\" y1=\"150\" x2=\"%d\" y2=\"150\" stroke=\"black\"/>\n",L,W-20
  print "<text x=\"10\" y=\"190\">Times in ms from request send. They are from a TRACED run: use them for order and count, not for speed.</text>\n</svg>" }' "$out/reads.tsv" >"$out/turn2.svg"
