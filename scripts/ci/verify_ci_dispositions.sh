#!/usr/bin/env bash
# Verifier for docs/ci/legacy-ci-dispositions-0.80.tsv (MT-13/MT-14).
# Offline mode checks schema, required tickets, and pinned LAB titles; --live <repo> also
# verifies live GitHub issue titles fail-closed via ${GH_BIN:-gh}.
set -euo pipefail

DEFAULT_TSV="docs/ci/legacy-ci-dispositions-0.80.tsv"
REQUIRED_TICKETS="#5510 #7073 #7001 #7983 #8853 #8155 #8219 #8220 #8222 #8223 #8224 #8225 #8227"

verify_file() {
  local target="$1" live_repo="${2:-}"
  local gh_bin="${GH_BIN:-gh}" line_no=0 tk grp st own disp live_row live_state live_title num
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
    BEGIN { n = split(req, arr, " "); for (i = 1; i <= n; i++) need[arr[i]] = 1 }
    NR == 1 {
      if ($1 != "ticket" || $2 != "group" || $3 != "state" || $4 != "owner" || $5 != "disposition" || NF != 5) {
        print "FAIL: invalid header" > "/dev/stderr"; bad = 1
      }
      next
    }
    {
      rows++
      if (NF != 5) { print "FAIL: line " NR " expected 5 cols, got " NF > "/dev/stderr"; bad = 1; next }
      for (i = 1; i <= 5; i++) if ($i == "") { print "FAIL: line " NR " empty col " i > "/dev/stderr"; bad = 1 }
      if ($2 != "legacy_ci" && $2 != "lab") { print "FAIL: line " NR " invalid group: " $2 > "/dev/stderr"; bad = 1 }
      if ($3 != "folded_080" && $3 != "tracked_080" && $3 != "lab_tracked" && $3 != "dropped") {
        print "FAIL: line " NR " invalid state: " $3 > "/dev/stderr"; bad = 1
      }
      if (($1 == "#5510" || $1 == "#7073" || $1 == "#7001" || $1 == "#7983" || $1 == "#8853") && $2 != "legacy_ci") {
        print "FAIL: line " NR " legacy ticket " $1 " must have group=legacy_ci" > "/dev/stderr"; bad = 1
      }
      exp_title = expected_lab_title($1)
      if (exp_title != "" && $5 != exp_title) {
        print "FAIL: line " NR " LAB ticket " $1 " title mismatch" > "/dev/stderr"; bad = 1
      }
      if ($1 in seen) { print "FAIL: line " NR " duplicate ticket: " $1 > "/dev/stderr"; bad = 1 }
      seen[$1] = 1
    }
    END {
      if (rows == 0) { print "FAIL: no data rows" > "/dev/stderr"; exit 2 }
      for (t in need) if (!(t in seen)) { print "FAIL: missing required ticket " t > "/dev/stderr"; bad = 1 }
      if (bad) exit 1
    }
  ' "${target}" || return $?

  if [[ -n "${live_repo}" ]]; then
    while IFS=$'\t' read -r tk grp st own disp || [[ -n "${tk}" ]]; do
      line_no=$((line_no + 1))
      [[ "${line_no}" -eq 1 || "${grp}" != "lab" ]] && continue
      num="${tk#\#}"
      live_row="$("${gh_bin}" issue view "${num}" --repo "${live_repo}" --json state,title --jq '[.state,.title]|@tsv')" || {
        echo "FAIL: live gh lookup failed for ${tk}" >&2; return 2
      }
      live_state="${live_row%%$'\t'*}"
      live_title="${live_row#*$'\t'}"
      if [[ "${st}" == "lab_tracked" && "${live_state}" != "OPEN" ]]; then
        echo "FAIL: live state mismatch for ${tk}: live='${live_state}' expected='OPEN'" >&2
        return 1
      fi
      if [[ "${live_title}" != "${disp}" ]]; then
        echo "FAIL: live title mismatch for ${tk}: live='${live_title}' tsv='${disp}'" >&2
        return 1
      fi
    done < "${target}"
  fi
}

assert_rc() {
  local want="$1" label="$2"; shift 2
  local rc=0
  "$@" 2>/dev/null || rc=$?
  [[ "${rc}" -eq "${want}" ]] || { echo "SELF-TEST FAIL (${label}): expected rc=${want}, got ${rc}" >&2; return 1; }
}

run_self_test() {
  local tmpdir; tmpdir="$(mktemp -d)"
  trap 'rm -rf "${tmpdir:-}"' RETURN

  local valid="${tmpdir}/valid.tsv"
  printf 'ticket\tgroup\tstate\towner\tdisposition\n' > "${valid}"
  local t grp st disp
  for t in ${REQUIRED_TICKETS}; do
    grp="lab"; st="lab_tracked"; disp="concrete action"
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
  grep -v '^#8225' "${valid}" > "${tmpdir}/missing.tsv"
  assert_rc 1 "missing #8225" verify_file "${tmpdir}/missing.tsv"
  sed 's/aprender-cop//' "${valid}" > "${tmpdir}/empty_owner.tsv"
  assert_rc 1 "empty owner" verify_file "${tmpdir}/empty_owner.tsv"
  : > "${tmpdir}/empty.tsv"
  assert_rc 2 "empty file" verify_file "${tmpdir}/empty.tsv"
  sed 's/\tlab\t/\tother\t/' "${valid}" > "${tmpdir}/bad_group.tsv"
  assert_rc 1 "bad group" verify_file "${tmpdir}/bad_group.tsv"
  cp "${valid}" "${tmpdir}/dup.tsv"
  printf '#8225\tlab\tlab_tracked\taprender-cop\tdup\n' >> "${tmpdir}/dup.tsv"
  assert_rc 1 "dup ticket" verify_file "${tmpdir}/dup.tsv"
  sed 's/\tlab_tracked\t/\tinvalid_state\t/' "${valid}" > "${tmpdir}/bad_state.tsv"
  assert_rc 1 "bad state" verify_file "${tmpdir}/bad_state.tsv"
  sed 's/^#5510\tlegacy_ci\t/#5510\tlab\t/' "${valid}" > "${tmpdir}/misclass.tsv"
  assert_rc 1 "misclassified legacy" verify_file "${tmpdir}/misclass.tsv"
  sed 's/LAB: MQ feeder required-set check red (#6175)/LAB: renamed (#6175)/' "${valid}" > "${tmpdir}/bad_title.tsv"
  assert_rc 1 "bad LAB title" verify_file "${tmpdir}/bad_title.tsv"

  local mock_gh="${tmpdir}/mock_gh.sh"
  cat > "${mock_gh}" <<EOF
#!/usr/bin/env bash
st="OPEN"
if [[ "\${CLOSE_8225:-0}" == "1" && "\${3:-}" == "8225" ]]; then st="CLOSED"; fi
if [[ "\${RENAME_8225:-0}" == "1" && "\${3:-}" == "8225" ]]; then printf '%s\t%s\n' "\$st" "LAB: renamed live title"; exit 0; fi
awk -F'\t' -v id="#\${3:-}" -v s="\$st" '\$1 == id { printf "%s\t%s\n", s, \$5; exit }' "${valid}"
EOF
  chmod +x "${mock_gh}"
  GH_BIN="${mock_gh}" verify_file "${valid}" "paiml/aprender"
  GH_BIN="${mock_gh}" RENAME_8225=1 assert_rc 1 "live title rename" verify_file "${valid}" "paiml/aprender"
  GH_BIN="${mock_gh}" CLOSE_8225=1 assert_rc 1 "live closed LAB issue" verify_file "${valid}" "paiml/aprender"

  echo "SELF-TEST PASS: all 12 assertions passed"
}

main() {
  local live_repo="" target=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --self-test) run_self_test; return 0 ;;
      --live) [[ $# -ge 2 ]] || { echo "FAIL: --live requires <owner/repo>" >&2; exit 2; }; live_repo="$2"; shift 2 ;;
      *) target="$1"; shift ;;
    esac
  done
  target="${target:-${DEFAULT_TSV}}"
  verify_file "${target}" "${live_repo}"
  echo "PASS: ${target} verified (13/13 tickets)"
}

main "$@"
