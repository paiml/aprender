#!/usr/bin/env bash
# usage: analyze.sh parity-*.json  : counts flips itself from cpu_argmax / gpu_argmax
for f in "$@"; do
  sed -n '/^{/,$p' "$f" | jq -r --arg f "$f" '
    (.metrics|min_by(.cosine_similarity)) as $m
    | "\($f) positions=\(.metrics|length) min_cos=\($m.cosine_similarity) at=\($m.position) below0.95=\([.metrics[]|select(.cosine_similarity<0.95)]|length) flips=\([.metrics[]|select(.cpu_argmax!=.gpu_argmax)]|length) passed=\(.passed) failed=\(.failed) parity=\(.parity)"'
done
