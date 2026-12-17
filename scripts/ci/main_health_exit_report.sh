#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s [--days N] [--strict] <jsonl_file> | --self-test\n' "$0" >&2
  exit 2
}

run_report() {
  local days="$1"
  local strict="$2"
  local jsonl_file="$3"

  if [ ! -f "$jsonl_file" ] || [ ! -s "$jsonl_file" ]; then
    printf 'ERROR: missing or empty jsonl file: %s\n' "$jsonl_file" >&2
    return 2
  fi

  local rc=0
  tail -n "$days" "$jsonl_file" | awk -v strict="$strict" '
    function get_num(line, key,    pat, s) {
      pat = "\"" key "\":[0-9]+"
      if (match(line, pat)) {
        s = substr(line, RSTART, RLENGTH)
        sub(/^[^:]+:/, "", s)
        return s + 0
      }
      return ""
    }
    BEGIN { rows = 0; commits = 0; judged = 0; green = 0; never = 0 }
    /^[[:space:]]*$/ { next }
    {
      c = get_num($0, "commits")
      j = get_num($0, "judged")
      g = get_num($0, "green_judged")
      n = get_num($0, "never_judged")
      t = get_num($0, "median_time_to_green_s")
      if (c == "" || j == "" || g == "" || n == "" || t == "") {
        printf "ERROR: malformed jsonl row at line %d\n", NR > "/dev/stderr"
        exit 2
      }
      rows++
      commits += c; judged += j; green += g; never += n
      ttg[rows] = t
    }
    END {
      if (rows == 0 || commits == 0) {
        printf "ERROR: zero commits in input\n" > "/dev/stderr"
        exit 2
      }
      for (i = 2; i <= rows; i++) {
        v = ttg[i]; k = i - 1
        while (k >= 1 && ttg[k] > v) {
          ttg[k + 1] = ttg[k]; k--
        }
        ttg[k + 1] = v
      }
      if (rows % 2 == 1) {
        med_s = ttg[(rows + 1) / 2]
      } else {
        med_s = (ttg[rows / 2] + ttg[rows / 2 + 1]) / 2
      }
      green_pct = (judged > 0) ? (100.0 * green / judged) : 0.0
      never_pct = 100.0 * never / commits
      med_min = med_s / 60.0

      status = "PASS"
      if (green_pct < 85.0 || never_pct > 5.0 || med_min > 60.0) {
        status = "WARN"
      }

      printf "main-health (%dd): commits=%d judged=%d green_share=%.1f%% never_judged=%.1f%% median_ttg=%.1fm\n",
        rows, commits, judged, green_pct, never_pct, med_min
      printf "STATUS: %s\n", status

      if (strict == 1 && status == "WARN") exit 1
    }
  ' || rc=$?
  return "$rc"
}

run_self_test() {
  local tmpdir
  tmpdir=$(mktemp -d)
  trap 'if [ -n "${tmpdir:-}" ] && [ "$tmpdir" != "/" ]; then rm -rf "${tmpdir:?}"; fi' EXIT

  # (a) Healthy 7-day fixture -> STATUS: PASS, rc=0 under --strict
  local i
  : > "$tmpdir/healthy.jsonl"
  for i in 1 2 3 4 5 6 7; do
    printf '{"date":"2026-12-1%d","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' "$i" >> "$tmpdir/healthy.jsonl"
  done
  local out_a rc_a=0
  out_a=$(run_report 7 1 "$tmpdir/healthy.jsonl") || rc_a=$?
  if [ "$rc_a" -ne 0 ]; then
    printf 'FAIL (a) expected rc=0 under --strict, got %d\n' "$rc_a" >&2
    exit 1
  fi
  case "$out_a" in
    *'STATUS: PASS'*) ;;
    *) printf 'FAIL (a) expected STATUS: PASS, got: %s\n' "$out_a" >&2; exit 1 ;;
  esac

  # (b) Degraded fixture (green_share < 85%, never_judged > 5%) -> STATUS: WARN, rc=1 strict, rc=0 LAB
  : > "$tmpdir/degraded.jsonl"
  for i in 1 2 3 4 5 6 7; do
    printf '{"date":"2026-12-1%d","commits":10,"judged":9,"green_judged":7,"never_judged":1,"longest_red_stretch":2,"median_time_to_green_s":1200}\n' "$i" >> "$tmpdir/degraded.jsonl"
  done
  local out_b rc_b_strict=0 rc_b_lab=0
  out_b=$(run_report 7 1 "$tmpdir/degraded.jsonl") || rc_b_strict=$?
  if [ "$rc_b_strict" -ne 1 ]; then
    printf 'FAIL (b) expected rc=1 under --strict, got %d\n' "$rc_b_strict" >&2
    exit 1
  fi
  case "$out_b" in
    *'STATUS: WARN'*) ;;
    *) printf 'FAIL (b) expected STATUS: WARN, got: %s\n' "$out_b" >&2; exit 1 ;;
  esac
  run_report 7 0 "$tmpdir/degraded.jsonl" >/dev/null || rc_b_lab=$?
  if [ "$rc_b_lab" -ne 0 ]; then
    printf 'FAIL (b) expected rc=0 in LAB mode, got %d\n' "$rc_b_lab" >&2
    exit 1
  fi

  # (c) Empty file -> rc=2 (anti-vacuity)
  : > "$tmpdir/empty.jsonl"
  local rc_c=0
  run_report 7 0 "$tmpdir/empty.jsonl" 2>/dev/null || rc_c=$?
  if [ "$rc_c" -ne 2 ]; then
    printf 'FAIL (c) expected rc=2 for empty file, got %d\n' "$rc_c" >&2
    exit 1
  fi

  printf 'PASS: main_health_exit_report.sh self-test\n'
}

main() {
  local days=7
  local strict=0
  local jsonl_file=""

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --self-test) run_self_test; return 0 ;;
      --days) [ "$#" -ge 2 ] || usage; days="$2"; shift 2 ;;
      --strict) strict=1; shift ;;
      -h|--help|-*) usage ;;
      *) jsonl_file="$1"; shift ;;
    esac
  done

  if ! [[ "$days" =~ ^[1-9][0-9]*$ ]]; then
    printf 'ERROR: --days must be a positive integer: %s\n' "$days" >&2
    exit 2
  fi
  [ -n "$jsonl_file" ] || usage
  run_report "$days" "$strict" "$jsonl_file"
}

main "$@"
