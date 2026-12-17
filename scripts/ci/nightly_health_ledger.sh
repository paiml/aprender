#!/usr/bin/env bash
# nightly_health_ledger.sh — Summarize nightly CI per-job health from TSV to JSONL.
# Usage:
#   nightly_health_ledger.sh --window-days <N> [--as-of YYYY-MM-DD] <tsv_file>
#   nightly_health_ledger.sh --self-test
set -euo pipefail

die_input() {
  echo "error: $*" >&2
  exit 2
}

summarize_tsv() {
  local window_days="$1"
  local as_of="$2"
  local tsv_file="$3"

  if [[ ! -f "${tsv_file}" ]] || [[ ! -s "${tsv_file}" ]]; then
    die_input "missing or empty TSV file: ${tsv_file}"
  fi

  local cutoff
  cutoff="$(date -u -d "${as_of} - $((window_days - 1)) days" +%Y-%m-%d)"

  LC_ALL=C awk -v win="${window_days}" -v cutoff="${cutoff}" -v as_of="${as_of}" '
    BEGIN { FS = "\t"; err = 0 }
    /^[[:space:]]*$/ { next }
    {
      if (NF < 3) {
        printf("error: line %d has fewer than 3 tab-separated columns\n", NR) > "/dev/stderr"
        err = 1; exit 2
      }
      d = $1; job = $2; conc = $3
      if (d !~ /^[0-9]{4}-[0-9]{2}-[0-9]{2}$/) {
        printf("error: line %d has invalid date: %s\n", NR, d) > "/dev/stderr"
        err = 1; exit 2
      }
      if (job == "") {
        printf("error: line %d has empty job name\n", NR) > "/dev/stderr"
        err = 1; exit 2
      }
      if (conc != "success" && conc != "failure" && conc != "cancelled" && conc != "skipped") {
        printf("error: line %d has invalid conclusion: %s\n", NR, conc) > "/dev/stderr"
        err = 1; exit 2
      }
      if (d < cutoff || d > as_of) {
        next
      }
      seen[job] = 1
      runs[job]++
      counts[job, conc]++
    }
    END {
      if (err) {
        exit 2
      }
      n = 0
      for (j in seen) {
        n++
        jobs[n] = j
      }
      if (n == 0) {
        print "error: no valid rows in TSV file" > "/dev/stderr"
        exit 2
      }
      for (i = 1; i <= n; i++) {
        for (k = i + 1; k <= n; k++) {
          if (jobs[i] > jobs[k]) {
            tmp = jobs[i]
            jobs[i] = jobs[k]
            jobs[k] = tmp
          }
        }
      }
      for (i = 1; i <= n; i++) {
        j = jobs[i]
        s = counts[j, "success"] + 0
        f = counts[j, "failure"] + 0
        c = counts[j, "cancelled"] + 0
        sk = counts[j, "skipped"] + 0
        r = runs[j] + 0
        denom = s + f
        pct = (denom == 0) ? 0 : int((100 * s) / denom)
        ej = j
        gsub(/\\/, "\\\\", ej)
        gsub(/"/, "\\\"", ej)
        printf("{\"job\":\"%s\",\"window_days\":%d,\"runs\":%d,\"success\":%d,\"failure\":%d,\"cancelled\":%d,\"skipped\":%d,\"pass_rate_pct\":%d}\n",
          ej, win, r, s, f, c, sk, pct)
      }
    }
  ' "${tsv_file}"
}

run_self_test() {
  local tmpdir rc=0
  tmpdir="$(mktemp -d)"
  trap "rm -rf '${tmpdir}'" EXIT

  local fixture="${tmpdir}/nightly.tsv"
  printf '2026-12-15\tbuild-linux\tsuccess\n2026-12-16\tbuild-linux\tsuccess\n2026-12-15\tlint-check\tsuccess\n2026-12-16\tlint-check\tfailure\n2026-12-17\tlint-check\tfailure\n' > "${fixture}"

  local actual expected
  actual="$(summarize_tsv 7 2026-12-17 "${fixture}")"
  expected='{"job":"build-linux","window_days":7,"runs":2,"success":2,"failure":0,"cancelled":0,"skipped":0,"pass_rate_pct":100}
{"job":"lint-check","window_days":7,"runs":3,"success":1,"failure":2,"cancelled":0,"skipped":0,"pass_rate_pct":33}'

  if [[ "${actual}" != "${expected}" ]]; then
    echo "FAIL (a): JSONL output mismatch" >&2
    echo "expected:" >&2
    echo "${expected}" >&2
    echo "actual:" >&2
    echo "${actual}" >&2
    return 1
  fi

  local empty_file="${tmpdir}/empty.tsv"
  : > "${empty_file}"
  if (summarize_tsv 7 2026-12-17 "${empty_file}") >/dev/null 2>&1; then
    echo "FAIL (b): empty file should fail with rc=2" >&2; return 1
  else
    rc=$?; [[ "${rc}" -eq 2 ]] || { echo "FAIL (b): empty file returned rc=${rc}, expected 2" >&2; return 1; }
  fi

  local bad_file="${tmpdir}/bad.tsv"
  printf '2026-12-15\tbuild-linux\tbogus\n' > "${bad_file}"
  if (summarize_tsv 7 2026-12-17 "${bad_file}") >/dev/null 2>&1; then
    echo "FAIL (c): unknown conclusion should fail with rc=2" >&2; return 1
  else
    rc=$?; [[ "${rc}" -eq 2 ]] || { echo "FAIL (c): unknown conclusion returned rc=${rc}, expected 2" >&2; return 1; }
  fi

  local stale_file="${tmpdir}/stale.tsv"
  printf '2019-01-01\tbuild-linux\tfailure\n2026-12-15\tbuild-linux\tsuccess\n' > "${stale_file}"
  local stale_actual stale_expected
  stale_actual="$(main --window-days 7 --as-of 2026-12-17 "${stale_file}")"
  stale_expected='{"job":"build-linux","window_days":7,"runs":1,"success":1,"failure":0,"cancelled":0,"skipped":0,"pass_rate_pct":100}'
  if [[ "${stale_actual}" != "${stale_expected}" ]]; then
    echo "FAIL (d): stale row was not excluded by --as-of/--window-days" >&2; return 1
  fi

  local mid_bad="${tmpdir}/mid_bad.tsv"
  printf '2026-12-15\tbuild-linux\tsuccess\nnot-a-date\tbuild-linux\tsuccess\n2026-12-16\tlint-check\tsuccess\n' > "${mid_bad}"
  local mid_out
  if mid_out="$(summarize_tsv 7 2026-12-17 "${mid_bad}" 2>/dev/null)"; then
    echo "FAIL (e): malformed middle row should fail with rc=2" >&2; return 1
  else
    rc=$?
    if [[ "${rc}" -ne 2 ]] || [[ -n "${mid_out}" ]]; then
      echo "FAIL (e): expected rc=2 and empty stdout, got rc=${rc} out=${mid_out}" >&2; return 1
    fi
  fi

  echo "PASS: nightly_health_ledger.sh --self-test (5/5 assertions)"
}

main() {
  if [[ $# -eq 1 ]] && [[ "$1" == "--self-test" ]]; then
    run_self_test
    return 0
  fi

  local window_days="" as_of="" tsv_file=""
  as_of="$(date -u +%Y-%m-%d)"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --window-days)
        [[ $# -ge 2 ]] || die_input "missing value for --window-days"
        window_days="$2"
        shift 2
        ;;
      --as-of)
        [[ $# -ge 2 ]] || die_input "missing value for --as-of"
        as_of="$2"
        shift 2
        ;;
      -*)
        die_input "unknown option: $1"
        ;;
      *)
        [[ -z "${tsv_file}" ]] || die_input "unexpected extra argument: $1"
        tsv_file="$1"
        shift
        ;;
    esac
  done

  if [[ -z "${window_days}" ]] || [[ -z "${tsv_file}" ]]; then
    die_input "usage: $0 --window-days <N> [--as-of YYYY-MM-DD] <tsv_file> | --self-test"
  fi
  if [[ ! "${window_days}" =~ ^[0-9]+$ ]] || [[ "${window_days}" -le 0 ]]; then
    die_input "window-days must be a positive integer: ${window_days}"
  fi
  if [[ ! "${as_of}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || ! date -u -d "${as_of}" >/dev/null 2>&1; then
    die_input "as-of must be a valid YYYY-MM-DD date: ${as_of}"
  fi

  summarize_tsv "${window_days}" "${as_of}" "${tsv_file}"
}

main "$@"
