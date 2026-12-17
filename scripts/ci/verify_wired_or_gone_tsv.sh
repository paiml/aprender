#!/usr/bin/env bash
set -euo pipefail

# Verify docs/roadmaps/wired-or-gone-0.79.tsv against repo root.
# Exit codes: 0=pass, 1=validation error, 2=anti-vacuity (empty/missing TSV).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_TSV="${REPO_ROOT}/docs/roadmaps/wired-or-gone-0.79.tsv"

verify_tsv() {
  local tsv_path="$1"
  local root_dir="$2"
  local close_check="$3"

  if [ ! -f "${tsv_path}" ]; then
    echo "ERROR: TSV not found: ${tsv_path}" >&2
    return 2
  fi

  local row_count
  row_count=$(awk 'NR > 1 && NF > 0 { c++ } END { print c + 0 }' "${tsv_path}")
  if [ "${row_count}" -eq 0 ]; then
    echo "ERROR: TSV has no data rows (anti-vacuity): ${tsv_path}" >&2
    return 2
  fi

  local header
  header=$(head -n 1 "${tsv_path}")
  if [ "${header}" != $'path\tticket\tstate\ttarget_verb' ]; then
    echo "ERROR: invalid header in ${tsv_path}: ${header}" >&2
    return 1
  fi

  local rc=0
  local line_no=1
  while IFS=$'\t' read -r path ticket state target_verb extra || [ -n "${path}${ticket}${state}${target_verb}${extra}" ]; do
    line_no=$((line_no + 1))
    [ -z "${path}" ] && continue
    if [ -n "${extra:-}" ] || [ -z "${ticket:-}" ] || [ -z "${state:-}" ] || [ -z "${target_verb:-}" ]; then
      echo "ERROR: line ${line_no}: expected 4 tab-separated columns" >&2
      rc=1
      continue
    fi
    case "${state}" in
      wired|to_wire|to_remove|removed) ;;
      *)
        echo "ERROR: line ${line_no}: unknown state '${state}'" >&2
        rc=1
        continue
        ;;
    esac
    if [ "${close_check}" = "1" ] && { [ "${state}" = "to_wire" ] || [ "${state}" = "to_remove" ]; }; then
      echo "ERROR: line ${line_no}: close-check failed for '${path}' (state=${state})" >&2
      rc=1
    fi
    if [ "${path}" = "REMOVED" ] && [ "${state}" != "removed" ]; then
      echo "ERROR: line ${line_no}: REMOVED path requires state=removed (got state=${state})" >&2
      rc=1
    elif [ "${state}" = "removed" ] && [ "${path}" != "REMOVED" ] && [ -e "${root_dir}/${path}" ]; then
      echo "ERROR: line ${line_no}: removed row '${path}' still exists on disk" >&2
      rc=1
    elif [ "${state}" != "removed" ]; then
      if [ ! -f "${root_dir}/${path}" ]; then
        echo "ERROR: line ${line_no}: missing file '${path}' (state=${state})" >&2
        rc=1
      fi
    fi
  done < <(tail -n +2 "${tsv_path}")

  return "${rc}"
}

assert_rc() {
  local label="$1"
  local expected_rc="$2"
  shift 2
  local actual_rc=0
  "$@" >/dev/null 2>&1 || actual_rc=$?
  if [ "${actual_rc}" -ne "${expected_rc}" ]; then
    echo "FAIL [${label}]: expected rc=${expected_rc}, got rc=${actual_rc}" >&2
    return 1
  fi
  echo "PASS [${label}]: rc=${actual_rc}"
}

run_self_test() {
  local tmp_dir
  tmp_dir=$(mktemp -d)
  trap 'rm -rf "${tmp_dir}"' RETURN

  mkdir -p "${tmp_dir}/src"
  : > "${tmp_dir}/src/ok.rs"

  printf 'path\tticket\tstate\ttarget_verb\nsrc/ok.rs\tWG-01\twired\tapr:ok\n' > "${tmp_dir}/valid.tsv"
  printf 'path\tticket\tstate\ttarget_verb\nsrc/missing.rs\tWG-01\twired\tapr:missing\n' > "${tmp_dir}/missing.tsv"
  printf 'path\tticket\tstate\ttarget_verb\nsrc/ok.rs\tWG-01\tbogus\tapr:ok\n' > "${tmp_dir}/bad_state.tsv"
  printf 'path\tticket\tstate\ttarget_verb\nsrc/ok.rs\tWG-01\tto_wire\tapr:ok\n' > "${tmp_dir}/to_wire.tsv"
  printf 'path\tticket\tstate\ttarget_verb\n' > "${tmp_dir}/empty.tsv"
  printf 'path\tticket\tstate\ttarget_verb\nsrc/missing.rs\tWG-01\twired\tapr:missing' > "${tmp_dir}/no_newline.tsv"
  printf 'path\tticket\tstate\ttarget_verb\nREMOVED\tWG-01\twired\tapr:removed\n' > "${tmp_dir}/removed_wired.tsv"
  printf 'path\tticket\tstate\ttarget_verb\nsrc/ok.rs\tWG-01\tremoved\tapr:removed\n' > "${tmp_dir}/removed_exists.tsv"

  assert_rc "valid fixture" 0 verify_tsv "${tmp_dir}/valid.tsv" "${tmp_dir}" 0
  assert_rc "missing file as wired" 1 verify_tsv "${tmp_dir}/missing.tsv" "${tmp_dir}" 0
  assert_rc "unknown state" 1 verify_tsv "${tmp_dir}/bad_state.tsv" "${tmp_dir}" 0
  assert_rc "close-check on to_wire" 1 verify_tsv "${tmp_dir}/to_wire.tsv" "${tmp_dir}" 1
  assert_rc "empty TSV anti-vacuity" 2 verify_tsv "${tmp_dir}/empty.tsv" "${tmp_dir}" 0
  assert_rc "missing file without trailing newline" 1 verify_tsv "${tmp_dir}/no_newline.tsv" "${tmp_dir}" 0
  assert_rc "REMOVED path with state=wired" 1 verify_tsv "${tmp_dir}/removed_wired.tsv" "${tmp_dir}" 0
  assert_rc "removed row pointing to existing file" 1 verify_tsv "${tmp_dir}/removed_exists.tsv" "${tmp_dir}" 0
}

main() {
  local close_check=0
  local tsv_file="${DEFAULT_TSV}"

  while [ $# -gt 0 ]; do
    case "$1" in
      --self-test)
        run_self_test
        exit 0
        ;;
      --close-check)
        close_check=1
        shift
        ;;
      --file)
        tsv_file="$2"
        shift 2
        ;;
      *)
        echo "Usage: $0 [--self-test] [--close-check] [--file <path>]" >&2
        exit 1
        ;;
    esac
  done

  verify_tsv "${tsv_file}" "${REPO_ROOT}" "${close_check}"
  echo "PASS: ${tsv_file} verified"
}

main "$@"
