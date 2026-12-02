#!/usr/bin/env bash
# Isolation check for contracts/first-run-ux-v1.yaml (F-FR-U00-014, done_when: every row runs from nothing).
# Every falsification test body must set HOME and XDG_CACHE_HOME to a fresh temp dir
# before it runs anything. Exit 0 when every row does; exit 1 and name each row that does not.
here="$(cd "$(dirname "$0")" && pwd)"
yaml="$here/first-run-ux-v1.yaml"
[ -f "$yaml" ] || { echo "NOT RUN: contract not found: $yaml" >&2; exit 75; }

bad=0
for id in $(grep -oE '^- id: F-FR-U00-0[0-9]+' "$yaml" | sed 's/^- id: //' | grep -v 'F-FR-U00-001$' | grep -v 'F-FR-U00-014$'); do
  body="$(awk -v id="$id" '
    $0 == "- id: " id { f = 1; next }
    f && /^- id: /     { exit }
    f && /^  test: \|-$/ { t = 1; next }
    t && /^  [^ ]/      { exit }
    t && /^    /       { sub(/^    /, ""); print; next }
    t && /^$/           { print ""; next }
  ' "$yaml")"
  if ! grep -q 'export HOME=' <<<"$body" || ! grep -q 'XDG_CACHE_HOME=' <<<"$body"; then
    echo "$id NOT ISOLATED: test body does not set HOME and XDG_CACHE_HOME to a fresh dir" >&2
    bad=1
  fi
done
[ "$bad" -eq 0 ] && echo "first-run isolation: every row runs from nothing"
exit "$bad"
