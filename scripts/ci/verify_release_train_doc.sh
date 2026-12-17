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

  local substr_doc="$tmpdir/substr_082.md"
  cat > "$substr_doc" <<'EOF'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY | #8991 |
| 10.82.0 | QUANT-AND-EVAL | #89900 |
| 0.83.0 | SPEED-CLOSE | #8992 |
| 0.84.0 | MODEL-LIFECYCLE | #8993 |
EOF

  rc=0
  verify_doc "$substr_doc" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "FAIL: self-test (d) substring 10.82.0/#89900 returned rc=$rc, expected 1" >&2
    return 1
  fi

  local prose_doc="$tmpdir/prose_082.md"
  cat > "$prose_doc" <<'EOF'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY | #8991 |
Release 0.82.0 is tracked in #8990 in prose only.
| 0.83.0 | SPEED-CLOSE | #8992 |
| 0.84.0 | MODEL-LIFECYCLE | #8993 |
EOF

  rc=0
  verify_doc "$prose_doc" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "FAIL: self-test (e) prose-only 0.82.0/#8990 returned rc=$rc, expected 1" >&2
    return 1
  fi

  local cross_col_doc="$tmpdir/cross_col_082.md"
  cat > "$cross_col_doc" <<'EOF'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY (see 0.82.0 #8990) | #8991 |
| 0.83.0 | SPEED-CLOSE | #8992 |
| 0.84.0 | MODEL-LIFECYCLE | #8993 |
EOF

  rc=0
  verify_doc "$cross_col_doc" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "FAIL: self-test (f) cross-column 0.82.0/#8990 in 0.81.0 row returned rc=$rc, expected 1" >&2
    return 1
  fi

  local wrong_epic_doc="$tmpdir/wrong_epic_082.md"
  cat > "$wrong_epic_doc" <<'EOF'
| 0.80.0 | MAIN-TRUST | #8989 |
| 0.81.0 | AGENT-GATEWAY | #8991 |
| 0.82.0 | QUANT-AND-EVAL | #8999 | depends on #8990 |
| 0.83.0 | SPEED-CLOSE | #8992 |
| 0.84.0 | MODEL-LIFECYCLE | #8993 |
EOF
  rc=0
  verify_doc "$wrong_epic_doc" 2>/dev/null || rc=$?
  [ "$rc" -eq 1 ] || { echo "FAIL: self-test (g) wrong epic in col3 returned rc=$rc, expected 1" >&2; return 1; }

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
