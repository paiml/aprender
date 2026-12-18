#!/usr/bin/env bash
set -euo pipefail

# Audit that every workflow in <workflows_dir> referencing merge_group or mg-
# is documented in <doc_file>. Pure bash + awk (no Python).

audit_workflows() {
  local workflows_dir="$1"
  local doc_file="$2"

  if [ ! -d "$workflows_dir" ]; then
    echo "ERROR: workflows directory not found: $workflows_dir" >&2
    return 2
  fi

  local yml_files=()
  local f
  for f in "$workflows_dir"/*.yml "$workflows_dir"/*.yaml; do
    [ -e "$f" ] && yml_files+=("$f")
  done

  if [ "${#yml_files[@]}" -eq 0 ]; then
    echo "ERROR: anti-vacuity: no workflow files found in $workflows_dir" >&2
    return 2
  fi

  if [ ! -f "$doc_file" ]; then
    echo "ERROR: documentation file not found: $doc_file" >&2
    return 1
  fi

  local missing=0
  local wf_base
  local rc
  local doc_rc
  for f in "${yml_files[@]}"; do
    rc=0
    grep -qE 'merge_group|mg-' "$f" || rc=$?
    if [ "$rc" -ge 2 ]; then
      echo "ERROR: grep failed (rc=$rc) on workflow file: $f" >&2
      return 2
    fi
    if [ "$rc" -eq 0 ]; then
      wf_base=$(basename "$f")
      doc_rc=0
      awk -v target="$wf_base" '
        BEGIN { found = 0; tlen = length(target) }
        {
          line = $0
          while ((pos = index(line, target)) > 0) {
            before = (pos == 1) ? "" : substr(line, pos - 1, 1)
            after_pos = pos + tlen
            after = (after_pos > length(line)) ? "" : substr(line, after_pos, 1)
            if (before !~ /[A-Za-z0-9._+-]/ && after !~ /[A-Za-z0-9._+-]/) {
              found = 1
              exit 0
            }
            line = substr(line, pos + 1)
          }
        }
        END { exit (found ? 0 : 1) }
      ' "$doc_file" || doc_rc=$?
      if [ "$doc_rc" -ge 2 ]; then
        echo "ERROR: awk failed (rc=$doc_rc) on documentation file: $doc_file" >&2
        return 2
      fi
      if [ "$doc_rc" -ne 0 ]; then
        echo "ERROR: undocumented merge_group/mg- workflow: $wf_base" >&2
        missing=1
      fi
    fi
  done

  if [ "$missing" -ne 0 ]; then
    return 1
  fi
  return 0
}

run_self_test() {
  local tmpdir
  tmpdir=$(mktemp -d)
  trap 'if [ -n "${tmpdir:-}" ] && [ -d "${tmpdir:-}" ]; then rm -rf "${tmpdir:?}"; fi' EXIT

  mkdir -p "$tmpdir/wf_ok" "$tmpdir/wf_empty"
  printf 'on:\n  merge_group:\n' > "$tmpdir/wf_ok/ci.yml"
  printf 'Documented: ci.yml\n' > "$tmpdir/doc.md"

  # (a) Documented fixture passes (rc=0)
  audit_workflows "$tmpdir/wf_ok" "$tmpdir/doc.md"

  # (b) Planted undocumented merge_group workflow fails (rc=1)
  printf 'on:\n  merge_group:\n' > "$tmpdir/wf_ok/undocumented.yml"
  local rc=0
  audit_workflows "$tmpdir/wf_ok" "$tmpdir/doc.md" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "SELF-TEST FAIL: expected rc=1 for undocumented workflow, got rc=$rc" >&2
    return 1
  fi

  # (c) Empty workflows dir fails (anti-vacuity rc=2)
  rc=0
  audit_workflows "$tmpdir/wf_empty" "$tmpdir/doc.md" 2>/dev/null || rc=$?
  if [ "$rc" -ne 2 ]; then
    echo "SELF-TEST FAIL: expected rc=2 for empty workflows dir, got rc=$rc" >&2
    return 1
  fi

  # (d) Unreadable workflow file fails closed (rc=2)
  mkdir -p "$tmpdir/wf_unreadable"
  printf 'on:\n  merge_group:\n' > "$tmpdir/wf_unreadable/secret.yml"
  chmod 000 "$tmpdir/wf_unreadable/secret.yml"
  rc=0
  audit_workflows "$tmpdir/wf_unreadable" "$tmpdir/doc.md" 2>/dev/null || rc=$?
  chmod 600 "$tmpdir/wf_unreadable/secret.yml"
  if [ "$rc" -ne 2 ]; then
    echo "SELF-TEST FAIL: expected rc=2 for unreadable workflow file, got rc=$rc" >&2
    return 1
  fi

  # (e) Undocumented quality.yml fails even when doc mentions nightly-quality.yml (rc=1)
  mkdir -p "$tmpdir/wf_substr"
  printf 'on:\n  merge_group:\n' > "$tmpdir/wf_substr/quality.yml"
  printf 'Documented: nightly-quality.yml\n' > "$tmpdir/doc_substr.md"
  rc=0
  audit_workflows "$tmpdir/wf_substr" "$tmpdir/doc_substr.md" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "SELF-TEST FAIL: expected rc=1 for substring-only doc match, got rc=$rc" >&2
    return 1
  fi

  # (f) Undocumented ci+.yml fails even when doc mentions ci.yml (rc=1)
  mkdir -p "$tmpdir/wf_plus"
  printf 'on:\n  merge_group:\n' > "$tmpdir/wf_plus/ci+.yml"
  rc=0
  audit_workflows "$tmpdir/wf_plus" "$tmpdir/doc.md" 2>/dev/null || rc=$?
  if [ "$rc" -ne 1 ]; then
    echo "SELF-TEST FAIL: expected rc=1 for regex-metachar workflow ci+.yml, got rc=$rc" >&2
    return 1
  fi

  echo "SELF-TEST PASS"
  return 0
}

if [ "${1:-}" = "--self-test" ]; then
  run_self_test
  exit 0
fi

WF_DIR="${1:-.github/workflows}"
DOC_FILE="${2:-docs/ci/github-dependence.md}"
audit_workflows "$WF_DIR" "$DOC_FILE"
echo "AUDIT PASS: all merge_group/mg- workflows documented in $DOC_FILE"
