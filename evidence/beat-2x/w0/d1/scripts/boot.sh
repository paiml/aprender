#!/usr/bin/env bash
# usage: boot.sh speed.csv : per model and kind, paired ratio A/B (default over other), median, CV, 95% bootstrap bounds of the mean ratio
awk -F, 'NR>1{k=$1" "$2; r[k" "$3" "$4]=$11; if($3>n[k])n[k]=$3; v[k" "$4" "++c[k" "$4]]=$11}
END{srand(1); for(k in n){m=0; for(i=1;i<=n[k];i++){a=r[k" "i" A"];b=r[k" "i" B"]; if(a&&b)q[++m]=a/b}
 if(!m)continue; for(s=1;s<=10000;s++){t=0;for(i=1;i<=m;i++)t+=q[1+int(rand()*m)];bs[s]=t/m}
 ns=asort(bs); mean=0; for(i=1;i<=m;i++)mean+=q[i]; mean/=m
 printf "%s pairs=%d ratio_mean=%.3f lcb95=%.3f ucb95=%.3f",k,m,mean,bs[250],bs[9750]
 for(z=1;z<=2;z++){arm=(z==1?"A":"B"); K=c[k" "arm]; S=0;SS=0; for(i=1;i<=K;i++){x=v[k" "arm" "i];S+=x;SS+=x*x} mu=S/K; sd=(K>1?sqrt((SS-K*mu*mu)/(K-1)):0); printf " %s_mean=%.1f %s_cv=%.1f%%",arm,mu,arm,100*sd/mu}
 printf "\n"; delete q; delete bs}}' "$1"
