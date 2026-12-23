#!/usr/bin/env bash
# usage: flips.sh parity-*.json > flips.csv (margin of the two best tokens is not in the output)
echo "run,position,token_id,cpu_argmax,gpu_argmax,cosine,max_abs_diff,kl,verdict"
for f in "$@"; do
  sed -n '/^{/,$p' "$f" | jq -r --arg r "$(basename "$f" .json)" '.metrics[]|select(.cpu_argmax!=.gpu_argmax)|[$r,.position,.token_id,.cpu_argmax,.gpu_argmax,.cosine_similarity,.max_abs_diff,.kl_divergence,.verdict]|@csv'
done
