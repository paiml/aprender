#!/bin/bash
# usage: stats.sh times.txt : median, range and a 95 % bootstrap interval of the per-pair median ratio
set -uo pipefail
awk '
function med(a,n,   i,j,t,b){for(i=1;i<=n;i++)b[i]=a[i]; for(i=2;i<=n;i++){t=b[i];for(j=i-1;j>0&&b[j]>t;j--)b[j+1]=b[j];b[j+1]=t} return n%2?b[(n+1)/2]:(b[n/2]+b[n/2+1])/2}
$2==2 && $1!="warm"{k=++c[$1]; v[$1,k]=$4*1000}
function side(e,   i,a,n,mn,mx){n=c[e]; mn=1e18; for(i=1;i<=n;i++){a[i]=v[e,i]; if(a[i]<mn)mn=a[i]; if(a[i]>mx)mx=a[i]} printf "%s n=%d median_ms=%.1f min_ms=%.1f max_ms=%.1f\n",e,n,med(a,n),mn,mx}
function ratio(num,den,   i,n,r,s,B,m,j,t,q){n=c[num]; for(i=1;i<=n;i++)r[i]=v[num,i]/v[den,i]; B=4000; srand(1); for(j=1;j<=B;j++){for(i=1;i<=n;i++)s[i]=r[int(rand()*n)+1]; m[j]=med(s,n)}
  for(i=2;i<=B;i++){t=m[i];for(q=i-1;q>0&&m[q]>t;q--)m[q+1]=m[q];m[q+1]=t}
  printf "ratio %s/%s median=%.3f lcb95=%.3f ucb95=%.3f pairs=%d\n",num,den,med(r,n),m[int(B*0.025)],m[int(B*0.975)],n}
END{side("selfA");side("selfB");side("apr");side("llama");ratio("selfB","selfA");ratio("llama","apr")}
' "$1"
