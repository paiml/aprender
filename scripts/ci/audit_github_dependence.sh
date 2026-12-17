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
  for f in "${yml_files[@]}"; do
    if grep -qE 'merge_group|mg-' "$f"; then
      wf_base=$(basename "$f")
      if ! awk -v target="$wf_base" 'index($0, target) > 0 { found=1; exit } END { exit !found }' "$doc_file"; then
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
