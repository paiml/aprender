#!/usr/bin/env bash
set -euo pipefail

# Verify docs/specifications/release-train-0.76-0.84.md lists all 5 upcoming
# releases (0.80.0..0.84.0) with their epic references.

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
    "0.83.0:#8992" \
    "0.84.0:#8993"
  do
    ver="${pair%%:*}"
    epic="${pair##*:}"
    if ! awk -v v="$ver" -v e="$epic" '
      BEGIN { found = 0 }
      index($0, v) > 0 && index($0, e) > 0 { found = 1 }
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
  cat > "$good_doc" <<'EOF'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY | #8991 |
| 0.82.0 | QUANT-AND-EVAL | #8990 |
| 0.83.0 | SPEED-CLOSE | #8992 |
| 0.84.0 | MODEL-LIFECYCLE | #8993 |
EOF

  local bad_doc="$tmpdir/missing_082.md"
  cat > "$bad_doc" <<'EOF'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY | #8991 |
| 0.83.0 | SPEED-CLOSE | #8992 |
| 0.84.0 | MODEL-LIFECYCLE | #8993 |
EOF

  local empty_doc="$tmpdir/empty.md"
  : > "$empty_doc"

  local rc=0
  verify_doc "$good_doc" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAIL: self-test (a) complete fixture returned rc=$rc, expected 0" >&2
    return 1
  fi

  rc=0
  verify_doc "$bad_doc" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "FAIL: self-test (b) missing 0.82.0 returned rc=$rc, expected 1" >&2
    return 1
  fi

  rc=0
  verify_doc "$empty_doc" 2>/dev/null || rc=$?
  if [ "$rc" -ne 2 ]; then
    echo "FAIL: self-test (c) empty file returned rc=$rc, expected 2" >&2
    return 1
  fi

  rc=0
  verify_doc "$tmpdir/nonexistent.md" 2>/dev/null || rc=$?
  if [ "$rc" -ne 2 ]; then
    echo "FAIL: self-test (c) missing file returned rc=$rc, expected 2" >&2
    return 1
  fi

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
