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
      split(d, dp, "-"); yr = dp[1] + 0; mo = dp[2] + 0; dy = dp[3] + 0
      maxd = (mo == 2) ? ((yr % 4 == 0 && (yr % 100 != 0 || yr % 400 == 0)) ? 29 : 28) : ((mo == 4 || mo == 6 || mo == 9 || mo == 11) ? 30 : 31)
      if (mo < 1 || mo > 12 || dy < 1 || dy > maxd) {
        printf("error: line %d has invalid calendar date: %s\n", NR, d) > "/dev/stderr"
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
      if (err) exit 2
      n = 0
      for (j in seen) jobs[++n] = j
      if (n == 0) { print "error: no valid rows in TSV file" > "/dev/stderr"; exit 2 }
      for (i = 1; i <= n; i++)
        for (k = i + 1; k <= n; k++)
          if (jobs[i] > jobs[k]) { tmp = jobs[i]; jobs[i] = jobs[k]; jobs[k] = tmp }
      for (i = 1; i <= n; i++) {
        j = jobs[i]
        s = counts[j, "success"] + 0
        f = counts[j, "failure"] + 0
        c = counts[j, "cancelled"] + 0
        sk = counts[j, "skipped"] + 0
        r = runs[j] + 0
        denom = s + f + c + sk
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
    echo "FAIL (a): JSONL output mismatch" >&2; return 1
  fi

  local empty_file="${tmpdir}/empty.tsv"
  : > "${empty_file}"
  rc=0; (summarize_tsv 7 2026-12-17 "${empty_file}") >/dev/null 2>&1 || rc=$?
  [[ "${rc}" -eq 2 ]] || { echo "FAIL (b): empty file rc=${rc}" >&2; return 1; }

  local bad_file="${tmpdir}/bad.tsv"
  printf '2026-12-15\tbuild-linux\tbogus\n' > "${bad_file}"
  rc=0; (summarize_tsv 7 2026-12-17 "${bad_file}") >/dev/null 2>&1 || rc=$?
  [[ "${rc}" -eq 2 ]] || { echo "FAIL (c): unknown conclusion rc=${rc}" >&2; return 1; }

  local stale_file="${tmpdir}/stale.tsv"
  printf '2019-01-01\tbuild-linux\tfailure\n2026-12-15\tbuild-linux\tsuccess\n' > "${stale_file}"
  local stale_actual stale_expected
  stale_actual="$(main --window-days 7 --as-of 2026-12-17 "${stale_file}")"
  stale_expected='{"job":"build-linux","window_days":7,"runs":1,"success":1,"failure":0,"cancelled":0,"skipped":0,"pass_rate_pct":100}'
  [[ "${stale_actual}" == "${stale_expected}" ]] || { echo "FAIL (d): stale row not excluded" >&2; return 1; }

  local mid_bad="${tmpdir}/mid_bad.tsv" mid_out
  printf '2026-12-15\tbuild-linux\tsuccess\nnot-a-date\tbuild-linux\tsuccess\n2026-12-16\tlint-check\tsuccess\n' > "${mid_bad}"
  rc=0; mid_out="$(summarize_tsv 7 2026-12-17 "${mid_bad}" 2>/dev/null)" || rc=$?
  [[ "${rc}" -eq 2 && -z "${mid_out}" ]] || { echo "FAIL (e): malformed middle row rc=${rc}" >&2; return 1; }

  local cal_bad="${tmpdir}/cal_bad.tsv" cal_out
  printf '2026-12-16\tbuild-linux\tsuccess\n2026-13-01\tbuild-linux\tfailure\n' > "${cal_bad}"
  if cal_out="$(summarize_tsv 7 2026-12-17 "${cal_bad}" 2>/dev/null)"; then
    echo "FAIL (f): calendar-invalid date should fail with rc=2" >&2; return 1
  else
    rc=$?; [[ "${rc}" -eq 2 && -z "${cal_out}" ]] || { echo "FAIL (f): expected rc=2 and empty stdout, got rc=${rc}" >&2; return 1; }
  fi

  local leap_bad="${tmpdir}/leap_bad.tsv" leap_out
  printf '2026-02-28\tbuild-linux\tsuccess\n2026-02-29\tbuild-linux\tfailure\n' > "${leap_bad}"
  if leap_out="$(summarize_tsv 7 2026-02-28 "${leap_bad}" 2>/dev/null)"; then
    echo "FAIL (f2): non-leap 2026-02-29 should fail with rc=2" >&2; return 1
  else
    rc=$?; [[ "${rc}" -eq 2 && -z "${leap_out}" ]] || { echo "FAIL (f2): expected rc=2 and empty stdout, got rc=${rc}" >&2; return 1; }
  fi

  local all_stale="${tmpdir}/all_stale.tsv"
  printf '2019-01-01\tbuild-linux\tsuccess\n' > "${all_stale}"
  if (summarize_tsv 7 2026-12-17 "${all_stale}") >/dev/null 2>&1; then
    echo "FAIL (g): all-stale file should fail with rc=2" >&2; return 1
  else
    rc=$?; [[ "${rc}" -eq 2 ]] || { echo "FAIL (g): all-stale file returned rc=${rc}, expected 2" >&2; return 1; }
  fi

  local zdenom="${tmpdir}/zdenom.tsv" zout zexp
  printf '2026-12-16\tskip-job\tskipped\n2026-12-17\tskip-job\tcancelled\n' > "${zdenom}"
  zout="$(summarize_tsv 7 2026-12-17 "${zdenom}")"
  zexp='{"job":"skip-job","window_days":7,"runs":2,"success":0,"failure":0,"cancelled":1,"skipped":1,"pass_rate_pct":0}'
  [[ "${zout}" == "${zexp}" ]] || { echo "FAIL (h): zero-denom mismatch: ${zout}" >&2; return 1; }

  local cdenom="${tmpdir}/cdenom.tsv" cout cexp
  printf '2026-12-17\tflaky-job\tsuccess\n2026-12-17\tflaky-job\tcancelled\n2026-12-17\tflaky-job\tcancelled\n2026-12-17\tflaky-job\tcancelled\n2026-12-17\tflaky-job\tcancelled\n2026-12-17\tflaky-job\tcancelled\n2026-12-17\tflaky-job\tcancelled\n' > "${cdenom}"
  cout="$(summarize_tsv 7 2026-12-17 "${cdenom}")"
  cexp='{"job":"flaky-job","window_days":7,"runs":7,"success":1,"failure":0,"cancelled":6,"skipped":0,"pass_rate_pct":14}'
  [[ "${cout}" == "${cexp}" ]] || { echo "FAIL (i): cancelled-in-denom mismatch: ${cout}" >&2; return 1; }

  local sdenom="${tmpdir}/sdenom.tsv" sout sexp
  printf '2026-12-17\tskip-heavy\tsuccess\n2026-12-17\tskip-heavy\tskipped\n2026-12-17\tskip-heavy\tskipped\n2026-12-17\tskip-heavy\tskipped\n2026-12-17\tskip-heavy\tskipped\n2026-12-17\tskip-heavy\tskipped\n2026-12-17\tskip-heavy\tskipped\n' > "${sdenom}"
  sout="$(summarize_tsv 7 2026-12-17 "${sdenom}")"
  sexp='{"job":"skip-heavy","window_days":7,"runs":7,"success":1,"failure":0,"cancelled":0,"skipped":6,"pass_rate_pct":14}'
  [[ "${sout}" == "${sexp}" ]] || { echo "FAIL (j): skipped-in-denom mismatch: ${sout}" >&2; return 1; }

  echo "PASS: nightly_health_ledger.sh --self-test (11/11 assertions)"
}

main() {
  if [[ $# -eq 1 ]] && [[ "$1" == "--self-test" ]]; then
    run_self_test
    return 0
  fi

  local window_days="" as_of="" tsv_file=""
  as_of="$(date -u +%Y-%m-%d)" # bashrs disable-line=DET002
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --window-days) [[ $# -ge 2 ]] || die_input "missing value for --window-days"; window_days="$2"; shift 2 ;;
      --as-of) [[ $# -ge 2 ]] || die_input "missing value for --as-of"; as_of="$2"; shift 2 ;;
      -*) die_input "unknown option: $1" ;;
      *) [[ -z "${tsv_file}" ]] || die_input "unexpected extra argument: $1"; tsv_file="$1"; shift ;;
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
