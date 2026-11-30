#!/usr/bin/env bash
# prev_final_tag.sh VERSION [CUTREF]
#
# Print the previous final release tag for VERSION, without the leading "v".
# The previous tag is the newest final vX.Y.Z strictly below VERSION that is an
# ancestor of CUTREF. This is the rule release.yml (T-5 gate) uses, and the
# nightly reconcile calls this script so both name the same window (#7537).
#
# CUTREF defaults to HEAD. Version sort alone is not enough: on this history
# v0.75.3 is not an ancestor of v0.75.4 (982ebfd is on another release line),
# so picking by sort alone names a window that cannot be judged.
#
# Exit codes: 0 printed a tag, 2 no final ancestor tag below VERSION (or usage).
set -euo pipefail

version="${1:-}"
cutref="${2:-HEAD}"
[ -n "$version" ] || { echo "usage: prev_final_tag.sh VERSION [CUTREF]" >&2; exit 2; }

candidates=$(git tag -l 'v*' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sed 's/^v//' | grep -vxF "$version" \
  | { sort -V; printf '%s\n' "$version"; } | sort -V | awk -v v="$version" '$0==v{exit} {print}' | sort -rV)

while IFS= read -r t; do
  [ -n "$t" ] || continue
  if git merge-base --is-ancestor "v$t" "$cutref" 2>/dev/null; then
    printf '%s\n' "$t"
    exit 0
  fi
done <<< "$candidates"

echo "prev_final_tag: no final ancestor tag below v$version on $cutref" >&2
exit 2
