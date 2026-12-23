#!/usr/bin/env bash
set -euo pipefail

# Verify docs/specifications/release-train-0.76-0.84.md lists releases 0.80.0 to
# 0.86.0 with their issue references.

DEFAULT_DOC="docs/specifications/release-train-0.76-0.84.md"

verify_doc() {
  local doc_path="$1"

  if [ ! -f "$doc_path" ] || [ ! -s "$doc_path" ]; then
    echo "ERROR: release train doc missing or empty: $doc_path" >&2
    return 2
  fi

  local missing=0
  local pair ver epic
  for pair in \
    "0.80.0:#8989" \
    "0.81.0:#8991" \
    "0.82.0:#8990" \
    "0.83.0:#9738" \
    "0.84.0:#8992" \
    "0.85.0:#8993" \
    "0.85.0:#8991" \
    "0.85.0:#8990" \
    "0.86.0:#9093"
  do
    ver="${pair%%:*}"
    epic="${pair##*:}"
    if ! awk -F'|' -v v="$ver" -v e="$epic" '
      BEGIN {
        found = 0
      }
      /^\|/ {
        col1 = $2
        col3 = $4
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", col1)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", col3)
        if (col1 == v && col3 ~ ("(^|[[:space:],])" e "([[:space:],]|$)")) {
          found = 1
        }
      }
      END { exit(found ? 0 : 1) }
    ' "$doc_path"; then
      echo "ERROR: missing release $ver ($epic) in $doc_path" >&2
      missing=1
    fi
  done

  if [ "$missing" -ne 0 ]; then
    return 1
  fi
  return 0
}

run_self_test() {
  SELF_TEST_TMPDIR="$(mktemp -d)"
  local tmpdir="$SELF_TEST_TMPDIR"
  trap 'rm -rf "${SELF_TEST_TMPDIR:?}"' EXIT

  local good_doc="$tmpdir/good.md"
  cat > "$good_doc" <<'DOC'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY | #8991 |
| 0.82.0 | QUANT-AND-EVAL | #8990 |
| 0.83.0 | CURRENT-MAIN | #9738 |
| 0.84.0 | SPEED-CLOSE | #8992 |
| 0.85.0 | MODEL-LIFECYCLE | #8993 #8991 #8990 |
| 0.86.0 | WASM-WORKBENCH | #9093 |
DOC

  # Each bad doc is the good doc with one row changed, so it can only fail for
  # the reason named.
  with_row() {
    awk -v v="$1" -v repl="$2" 'index($0, "| " v " |") == 1 { print repl; next } { print }' "$good_doc" > "$3"
  }

  local empty_doc="$tmpdir/empty.md"
  : > "$empty_doc"

  local rc=0
  verify_doc "$good_doc" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL: self-test (a) rc=$rc" >&2; return 1; }
  rc=0; verify_doc "$empty_doc" 2>/dev/null || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL: self-test (c) empty rc=$rc" >&2; return 1; }
  rc=0; verify_doc "$tmpdir/nonexistent.md" 2>/dev/null || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL: self-test (c) missing rc=$rc" >&2; return 1; }

  # id | row replaced | replacement
  local id ver repl bad_doc
  while IFS=';' read -r id ver repl; do
    bad_doc="$tmpdir/bad_$id.md"
    with_row "$ver" "$repl" "$bad_doc"
    rc=0; verify_doc "$bad_doc" 2>/dev/null || rc=$?
    [ "$rc" -eq 1 ] || { echo "FAIL: self-test ($id) rc=$rc" >&2; return 1; }
  done <<'CASES'
b;0.82.0;
d;0.82.0;| 10.82.0 | QUANT-AND-EVAL | #89900 |
e;0.82.0;Release 0.82.0 is tracked in #8990 in prose only.
f;0.82.0;| 0.81.0 | AGENT-GATEWAY (see 0.82.0 #8990) | #8991 |
g;0.82.0;| 0.82.0 | QUANT-AND-EVAL | #8999 | depends on #8990 |
h;0.82.0;| 0.83.0 | CURRENT-MAIN | #9738 #8990 |
i;0.82.0;| 10.82.0 | QUANT-AND-EVAL | #8990 |
j;0.82.0;| 0.82.0 | QUANT-AND-EVAL | #89900 |
k;0.83.0;| 0.83.0 | SPEED-CLOSE | #8992 |
l;0.84.0;| 0.84.0 | MODEL-LIFECYCLE | #8993 |
m;0.85.0;| 0.85.0 | WASM-WORKBENCH | #9093 |
CASES

  echo "PASS: verify_release_train_doc.sh --self-test"
  return 0
}

main() {
  if [ "${1:-}" = "--self-test" ]; then
    run_self_test
    exit $?
  fi

  local target="${1:-$DEFAULT_DOC}"
  verify_doc "$target"
  echo "PASS: $target"
}

main "$@"
