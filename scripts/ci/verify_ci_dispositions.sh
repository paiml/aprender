#!/usr/bin/env bash
set -euo pipefail

DEFAULT_TSV="docs/ci/legacy-ci-dispositions-0.80.tsv"
REQUIRED_TICKETS="#5510 #7073 #7001 #7983 #8853 #8155 #8219 #8220 #8222 #8223 #8224 #8225 #8227"

verify_file() {
  local target="$1"
  if [[ ! -s "${target}" ]]; then
    echo "FAIL: missing or empty dispositions file: ${target}" >&2
    return 2
  fi

  awk -F'\t' -v req="${REQUIRED_TICKETS}" '
    BEGIN {
      n = split(req, arr, " ")
      for (i = 1; i <= n; i++) need[arr[i]] = 1
    }
    NR == 1 {
      if ($1 != "ticket" || $2 != "group" || $3 != "state" || $4 != "owner" || $5 != "disposition" || NF != 5) {
        print "FAIL: invalid header" > "/dev/stderr"
        bad = 1
      }
      next
    }
    {
      rows++
      if (NF != 5) { print "FAIL: line " NR " expected 5 columns, got " NF > "/dev/stderr"; bad = 1; next }
      for (i = 1; i <= 5; i++) {
        if ($i == "") { print "FAIL: line " NR " has empty column " i > "/dev/stderr"; bad = 1 }
      }
      if ($2 != "legacy_ci" && $2 != "lab") {
        print "FAIL: line " NR " invalid group: " $2 > "/dev/stderr"; bad = 1
      }
      seen[$1] = 1
    }
    END {
      if (rows == 0) { print "FAIL: no data rows" > "/dev/stderr"; exit 2 }
      for (t in need) {
        if (!(t in seen)) { print "FAIL: missing required ticket " t > "/dev/stderr"; bad = 1 }
      }
      if (bad) exit 1
    }
  ' "${target}"
}

run_self_test() {
  local tmpdir
  tmpdir="$(mktemp -d)"
  trap 'rm -rf "${tmpdir:-}"' RETURN

  local valid="${tmpdir}/valid.tsv"
  printf 'ticket\tgroup\tstate\towner\tdisposition\n' > "${valid}"
  for t in ${REQUIRED_TICKETS}; do
    local grp="lab"
    local st="lab_tracked"
    case "${t}" in
      #5510|#7073|#7001|#7983|#8853) grp="legacy_ci"; st="folded_080" ;;
    esac
    printf '%s\t%s\t%s\taprender-cop\tconcrete action\n' "${t}" "${grp}" "${st}" >> "${valid}"
  done

  verify_file "${valid}"

  local missing="${tmpdir}/missing.tsv"
  grep -v '^#8225' "${valid}" > "${missing}"
  local rc=0
  verify_file "${missing}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: missing #8225 expected rc=1, got ${rc}" >&2
    return 1
  fi

  local empty_owner="${tmpdir}/empty_owner.tsv"
  sed 's/aprender-cop//' "${valid}" > "${empty_owner}"
  rc=0
  verify_file "${empty_owner}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: empty owner expected rc=1, got ${rc}" >&2
    return 1
  fi

  local empty_file="${tmpdir}/empty.tsv"
  : > "${empty_file}"
  rc=0
  verify_file "${empty_file}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 2 ]]; then
    echo "SELF-TEST FAIL: empty file expected rc=2, got ${rc}" >&2
    return 1
  fi

  echo "SELF-TEST PASS: all 4 assertions passed"
}

main() {
  if [[ "${1:-}" == "--self-test" ]]; then
    run_self_test
  else
    local target="${1:-${DEFAULT_TSV}}"
    verify_file "${target}"
    echo "PASS: ${target} verified (13/13 tickets)"
  fi
}

main "$@"
