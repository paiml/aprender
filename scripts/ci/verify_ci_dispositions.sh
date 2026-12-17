#!/usr/bin/env bash
# Offline verifier for docs/ci/legacy-ci-dispositions-0.80.tsv (pinned snapshot as of 2026-12-17).
# Intentionally makes no live gh calls: LAB titles are pinned in the table and checked against
# expected_lab_title(); --self-test asserts rc=1 on any table/title mismatch.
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
    function expected_lab_title(t) {
      if (t == "#8155") return "LAB: pr-review-quorum present - nightly receipt check of merged PRs"
      if (t == "#8219") return "LAB: a release surface hand-lists apr verbs or flags (#3745)"
      if (t == "#8220") return "LAB: the model ladder owes cells to model-cell commands (ladder-gap, #3745)"
      if (t == "#8222") return "LAB: nightly affected-set guards red (#5809)"
      if (t == "#8223") return "LAB: mutation runs outside the nightly (infra#3828)"
      if (t == "#8224") return "LAB: nightly pv census ratchet red (#4709)"
      if (t == "#8225") return "LAB: MQ feeder required-set check red (#6175)"
      if (t == "#8227") return "LAB: viz/present/db wasm32 build or .wasm size is red (#7510)"
      return ""
    }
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
      if ($3 != "folded_080" && $3 != "tracked_080" && $3 != "lab_tracked" && $3 != "dropped") {
        print "FAIL: line " NR " invalid state: " $3 > "/dev/stderr"; bad = 1
      }
      if (($1 == "#5510" || $1 == "#7073" || $1 == "#7001" || $1 == "#7983" || $1 == "#8853") && $2 != "legacy_ci") {
        print "FAIL: line " NR " legacy ticket " $1 " must have group=legacy_ci, got " $2 > "/dev/stderr"; bad = 1
      }
      exp_title = expected_lab_title($1)
      if (exp_title != "" && $5 != exp_title) {
        print "FAIL: line " NR " LAB ticket " $1 " disposition mismatch: expected \"" exp_title "\", got \"" $5 "\"" > "/dev/stderr"
        bad = 1
      }
      if ($1 in seen) {
        print "FAIL: line " NR " duplicate ticket: " $1 > "/dev/stderr"; bad = 1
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
    local disp="concrete action"
    case "${t}" in
      "#5510"|"#7073"|"#7001"|"#7983"|"#8853") grp="legacy_ci"; st="folded_080" ;;
      "#8155") disp="LAB: pr-review-quorum present - nightly receipt check of merged PRs" ;;
      "#8219") disp="LAB: a release surface hand-lists apr verbs or flags (#3745)" ;;
      "#8220") disp="LAB: the model ladder owes cells to model-cell commands (ladder-gap, #3745)" ;;
      "#8222") disp="LAB: nightly affected-set guards red (#5809)" ;;
      "#8223") disp="LAB: mutation runs outside the nightly (infra#3828)" ;;
      "#8224") disp="LAB: nightly pv census ratchet red (#4709)" ;;
      "#8225") disp="LAB: MQ feeder required-set check red (#6175)" ;;
      "#8227") disp="LAB: viz/present/db wasm32 build or .wasm size is red (#7510)" ;;
    esac
    printf '%s\t%s\t%s\taprender-cop\t%s\n' "${t}" "${grp}" "${st}" "${disp}" >> "${valid}"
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

  local bad_group="${tmpdir}/bad_group.tsv"
  sed 's/\tlab\t/\tother\t/' "${valid}" > "${bad_group}"
  rc=0
  verify_file "${bad_group}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: invalid group expected rc=1, got ${rc}" >&2
    return 1
  fi

  local dup_ticket="${tmpdir}/dup_ticket.tsv"
  cp "${valid}" "${dup_ticket}"
  printf '#8225\tlab\tlab_tracked\taprender-cop\tduplicate row\n' >> "${dup_ticket}"
  rc=0
  verify_file "${dup_ticket}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: duplicate ticket expected rc=1, got ${rc}" >&2
    return 1
  fi

  local bad_state="${tmpdir}/bad_state.tsv"
  sed 's/\tlab_tracked\t/\tinvalid_state\t/' "${valid}" > "${bad_state}"
  rc=0
  verify_file "${bad_state}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: invalid state expected rc=1, got ${rc}" >&2
    return 1
  fi

  local misclassified="${tmpdir}/misclassified.tsv"
  sed 's/^#5510\tlegacy_ci\t/#5510\tlab\t/' "${valid}" > "${misclassified}"
  rc=0
  verify_file "${misclassified}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: misclassified legacy ticket expected rc=1, got ${rc}" >&2
    return 1
  fi

  local bad_lab_title="${tmpdir}/bad_lab_title.tsv"
  sed 's/LAB: MQ feeder required-set check red (#6175)/LAB: MQ feeder required-set check red (#6175) — follows MT-12/' "${valid}" > "${bad_lab_title}"
  rc=0
  verify_file "${bad_lab_title}" 2>/dev/null || rc=$?
  if [[ "${rc}" -ne 1 ]]; then
    echo "SELF-TEST FAIL: mismatched LAB title expected rc=1, got ${rc}" >&2
    return 1
  fi

  echo "SELF-TEST PASS: all 9 assertions passed"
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
