#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s [--days N] [--strict] [--as-of YYYY-MM-DD] <jsonl_file> | --self-test\n' "$0" >&2
  exit 2
}

run_report() {
  local days="$1" strict="$2" as_of="$3" jsonl_file="$4" cutoff rc=0
  [ -f "$jsonl_file" ] && [ -s "$jsonl_file" ] || { printf 'ERROR: missing or empty: %s\n' "$jsonl_file" >&2; return 2; }
  cutoff=$(date -u -d "${as_of} - $((days - 1)) days" +%Y-%m-%d 2>/dev/null) || { printf 'ERROR: invalid --as-of: %s\n' "$as_of" >&2; return 2; }
  awk -v strict="$strict" -v days="$days" -v cutoff="$cutoff" -v as_of="$as_of" '
    function get_num(line, key,    pat, s) {
      pat = "\"" key "\":[0-9]+([,}[:space:]]|$)"
      if (match(line, pat)) {
        s = substr(line, RSTART, RLENGTH)
        sub(/^[^:]+:/, "", s); sub(/[,}[:space:]]$/, "", s)
        return s + 0
      }
      return ""
    }
    function valid_date(d,    y, m, day, maxd) {
      y = substr(d, 1, 4) + 0; m = substr(d, 6, 2) + 0; day = substr(d, 9, 2) + 0
      if (m < 1 || m > 12 || day < 1) return 0
      maxd = (m == 2) ? ((y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)) ? 29 : 28) : ((m == 4 || m == 6 || m == 9 || m == 11) ? 30 : 31)
      return (day <= maxd)
    }
    BEGIN { err = 0; total_rows = 0; rows = 0; distinct_days = 0; commits = 0; judged = 0; green = 0; never = 0 }
    /^[[:space:]]*$/ { next }
    {
      total_rows++
      if ($0 !~ /^[[:space:]]*\{[^{}]*\}[[:space:]]*$/) {
        printf "ERROR: malformed jsonl object at line %d\n", NR > "/dev/stderr"
        err = 1; exit 2
      }
      d = match($0, /"date":"[0-9]{4}-[0-9]{2}-[0-9]{2}"/) ? substr($0, RSTART + 8, 10) : ""
      c = get_num($0, "commits"); j = get_num($0, "judged"); g = get_num($0, "green_judged")
      n = get_num($0, "never_judged"); t = get_num($0, "median_time_to_green_s")
      if (d == "" || !valid_date(d) || c == "" || j == "" || g == "" || n == "" || t == "" || g > j || j > c || n > c) {
        printf "ERROR: malformed jsonl row at line %d\n", NR > "/dev/stderr"
        err = 1; exit 2
      }
      if (seen[d]++) {
        printf "ERROR: duplicate date %s at line %d\n", d, NR > "/dev/stderr"
        err = 1; exit 2
      }
      if (d < cutoff || d > as_of) next
      rows++; distinct_days++
      commits += c; judged += j; green += g; never += n; ttg[rows] = t
    }
    END {
      if (err) exit 2
      if (total_rows == 0) { printf "ERROR: no data rows in input\n" > "/dev/stderr"; exit 2 }
      if (rows > 0 && commits == 0) { printf "ERROR: zero commits in input\n" > "/dev/stderr"; exit 2 }
      med_s = 0
      if (rows > 0) {
        for (i = 2; i <= rows; i++) {
          v = ttg[i]; k = i - 1
          while (k >= 1 && ttg[k] > v) { ttg[k + 1] = ttg[k]; k-- }
          ttg[k + 1] = v
        }
        med_s = (rows % 2 == 1) ? ttg[(rows + 1) / 2] : (ttg[rows / 2] + ttg[rows / 2 + 1]) / 2
      }
      green_pct = (judged > 0) ? (100.0 * green / judged) : 0.0
      never_pct = (commits > 0) ? (100.0 * never / commits) : 0.0
      med_min = med_s / 60.0

      status = "PASS"
      if (rows == 0 || green_pct < 85.0 || never_pct > 5.0 || med_min > 60.0 || (strict == 1 && distinct_days < days)) status = "WARN"

      printf "main-health (%dd): commits=%d judged=%d green_share=%.1f%% never_judged=%.1f%% median_ttg=%.1fm\n",
        distinct_days, commits, judged, green_pct, never_pct, med_min
      printf "STATUS: %s\n", status

      if (strict == 1 && status == "WARN") exit 1
    }
  ' "$jsonl_file" || rc=$?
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
  out_a=$(run_report 7 1 "2026-12-17" "$tmpdir/healthy.jsonl") || rc_a=$?
  [ "$rc_a" -eq 0 ] || { printf 'FAIL (a) rc=%d\n' "$rc_a" >&2; exit 1; }
  case "$out_a" in *'STATUS: PASS'*) ;; *) printf 'FAIL (a) out=%s\n' "$out_a" >&2; exit 1 ;; esac

  # (b) Degraded fixture -> STATUS: WARN, rc=1 strict, rc=0 LAB
  : > "$tmpdir/degraded.jsonl"
  for i in 1 2 3 4 5 6 7; do
    printf '{"date":"2026-12-1%d","commits":10,"judged":9,"green_judged":7,"never_judged":1,"longest_red_stretch":2,"median_time_to_green_s":1200}\n' "$i" >> "$tmpdir/degraded.jsonl"
  done
  local out_b rc_b_strict=0 rc_b_lab=0
  out_b=$(run_report 7 1 "2026-12-17" "$tmpdir/degraded.jsonl") || rc_b_strict=$?
  [ "$rc_b_strict" -eq 1 ] || { printf 'FAIL (b) strict rc=%d\n' "$rc_b_strict" >&2; exit 1; }
  case "$out_b" in *'STATUS: WARN'*) ;; *) printf 'FAIL (b) out=%s\n' "$out_b" >&2; exit 1 ;; esac
  run_report 7 0 "2026-12-17" "$tmpdir/degraded.jsonl" >/dev/null || rc_b_lab=$?
  [ "$rc_b_lab" -eq 0 ] || { printf 'FAIL (b) lab rc=%d\n' "$rc_b_lab" >&2; exit 1; }

  # (c) Empty file -> rc=2 (anti-vacuity)
  : > "$tmpdir/empty.jsonl"
  local rc_c=0
  run_report 7 0 "2026-12-17" "$tmpdir/empty.jsonl" 2>/dev/null || rc_c=$?
  [ "$rc_c" -eq 2 ] || { printf 'FAIL (c) rc=%d\n' "$rc_c" >&2; exit 1; }

  # (d) 7 stale rows (2025-01-01..07) with --as-of 2026-12-17 --days 7 --strict -> rc=1
  : > "$tmpdir/stale.jsonl"
  for i in 1 2 3 4 5 6 7; do
    printf '{"date":"2025-01-0%d","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' "$i" >> "$tmpdir/stale.jsonl"
  done
  local rc_d=0
  run_report 7 1 "2026-12-17" "$tmpdir/stale.jsonl" >/dev/null || rc_d=$?
  [ "$rc_d" -eq 1 ] || { printf 'FAIL (d) rc=%d\n' "$rc_d" >&2; exit 1; }

  # (e) Single healthy row under 7d --strict -> rc=1
  printf '{"date":"2026-12-17","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' > "$tmpdir/single.jsonl"
  local rc_e=0
  run_report 7 1 "2026-12-17" "$tmpdir/single.jsonl" >/dev/null || rc_e=$?
  [ "$rc_e" -eq 1 ] || { printf 'FAIL (e) rc=%d\n' "$rc_e" >&2; exit 1; }

  # (f) 7 healthy rows + 1 trailing garbage line -> rc=2 and empty stdout
  cp "$tmpdir/healthy.jsonl" "$tmpdir/garbage.jsonl"
  printf 'not-json-garbage\n' >> "$tmpdir/garbage.jsonl"
  local out_f rc_f=0
  out_f=$(run_report 7 1 "2026-12-17" "$tmpdir/garbage.jsonl" 2>/dev/null) || rc_f=$?
  [ "$rc_f" -eq 2 ] && [ -z "$out_f" ] || { printf 'FAIL (f) rc=%d out=%s\n' "$rc_f" "$out_f" >&2; exit 1; }

  # (g) Mixed file: 6 valid rows + 2026-13-01 -> rc=2 and empty stdout
  head -n 6 "$tmpdir/healthy.jsonl" > "$tmpdir/bad_month.jsonl"
  printf '{"date":"2026-13-01","commits":10,"judged":10,"green_judged":0,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' >> "$tmpdir/bad_month.jsonl"
  local out_g rc_g=0; out_g=$(run_report 7 1 "2026-12-17" "$tmpdir/bad_month.jsonl" 2>/dev/null) || rc_g=$?
  [ "$rc_g" -eq 2 ] && [ -z "$out_g" ] || { printf 'FAIL (g) rc=%d out=%s\n' "$rc_g" "$out_g" >&2; exit 1; }
  # (h) Mixed file: non-leap 2026-02-29 AND century non-leap 2100-02-29 -> rc=2, empty stdout
  : > "$tmpdir/bad_leap.jsonl"
  for i in 3 4 5 6 7 8; do
    printf '{"date":"2026-02-2%d","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' "$i" >> "$tmpdir/bad_leap.jsonl"
  done
  cp "$tmpdir/bad_leap.jsonl" "$tmpdir/bad_century.jsonl"
  printf '{"date":"2026-02-29","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' >> "$tmpdir/bad_leap.jsonl"
  printf '{"date":"2100-02-29","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' >> "$tmpdir/bad_century.jsonl"
  local out_h rc_h=0 out_c rc_c2=0
  out_h=$(run_report 7 1 "2026-02-28" "$tmpdir/bad_leap.jsonl" 2>/dev/null) || rc_h=$?
  out_c=$(run_report 7 1 "2026-02-28" "$tmpdir/bad_century.jsonl" 2>/dev/null) || rc_c2=$?
  [ "$rc_h" -eq 2 ] && [ -z "$out_h" ] && [ "$rc_c2" -eq 2 ] && [ -z "$out_c" ] || { printf 'FAIL (h) rc=%d/%d\n' "$rc_h" "$rc_c2" >&2; exit 1; }
  # (i) Duplicate date, (j) green>judged & never>commits, (k) trailing text after }, (l) blank-only -> all rc=2, empty stdout
  cp "$tmpdir/healthy.jsonl" "$tmpdir/dup_date.jsonl"; head -n 1 "$tmpdir/healthy.jsonl" >> "$tmpdir/dup_date.jsonl"
  printf '{"date":"2026-12-17","commits":10,"judged":10,"green_judged":30,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' > "$tmpdir/bad_green.jsonl"
  printf '{"date":"2026-12-17","commits":10,"judged":10,"green_judged":9,"never_judged":11,"longest_red_stretch":1,"median_time_to_green_s":900}\n' > "$tmpdir/bad_never.jsonl"
  printf '{"date":"2026-12-17","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900} trailing\n' > "$tmpdir/bad_trail.jsonl"
  printf '   \n\t\n' > "$tmpdir/blank_only.jsonl"
  printf '{"date":"2026-12-17","commits":10,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":9e9}\n' > "$tmpdir/bad_exp.jsonl"
  printf '{"date":"2026-12-17","commits":10.5,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' > "$tmpdir/bad_dec.jsonl"
  printf '{"date":"2026-12-17","commits":10x,"judged":10,"green_judged":9,"never_judged":0,"longest_red_stretch":1,"median_time_to_green_s":900}\n' > "$tmpdir/bad_suf.jsonl"
  local f out_x rc_x
  for f in dup_date bad_green bad_never bad_trail blank_only bad_exp bad_dec bad_suf; do
    rc_x=0; out_x=$(run_report 7 1 "2026-12-17" "$tmpdir/${f}.jsonl" 2>/dev/null) || rc_x=$?
    [ "$rc_x" -eq 2 ] && [ -z "$out_x" ] || { printf 'FAIL (%s) rc=%d out=%s\n' "$f" "$rc_x" "$out_x" >&2; exit 1; }
  done
  printf 'PASS: main_health_exit_report.sh self-test\n'
}

main() {
  local days=7 strict=0 as_of="" jsonl_file=""
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --self-test) run_self_test; return 0 ;;
      --days) [ "$#" -ge 2 ] || usage; days="$2"; shift 2 ;;
      --as-of) [ "$#" -ge 2 ] || usage; as_of="$2"; shift 2 ;;
      --strict) strict=1; shift ;;
      -h|--help|-*) usage ;;
      *) jsonl_file="$1"; shift ;;
    esac
  done
  [[ "$days" =~ ^[1-9][0-9]*$ ]] || { printf 'ERROR: invalid --days: %s\n' "$days" >&2; exit 2; }
  if [ -z "$as_of" ]; then as_of=$(date -u +%Y-%m-%d) # bashrs disable-line=DET002
  elif ! [[ "$as_of" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then printf 'ERROR: invalid --as-of: %s\n' "$as_of" >&2; exit 2; fi
  [ -n "$jsonl_file" ] || usage
  run_report "$days" "$strict" "$as_of" "$jsonl_file"
}

main "$@"
