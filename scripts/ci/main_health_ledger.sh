#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s --day YYYY-MM-DD <tsv_file> | --self-test\n' "$0" >&2
  exit 2
}

compute_day() {
  local day="$1"
  local tsv_file="$2"

  if ! [[ "$day" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    printf 'ERROR: invalid date format: %s\n' "$day" >&2
    return 2
  fi
  if [ ! -f "$tsv_file" ] || [ ! -s "$tsv_file" ]; then
    printf 'ERROR: missing or empty input file: %s\n' "$tsv_file" >&2
    return 2
  fi

  awk -F'\t' -v day="$day" '
    BEGIN {
      commits = 0; judged = 0; green = 0; never = 0
      cur_red = 0; max_red = 0; bad = 0
    }
    {
      if (NF != 3 || $1 == "" || $3 !~ /^[0-9]+$/) {
        printf "ERROR: malformed row at line %d\n", NR > "/dev/stderr"
        bad = 1; exit 2
      }
      c = $2; d = $3 + 0
      commits++
      if (c == "success") {
        judged++; green++; cur_red = 0
        succ[green] = d
      } else if (c == "failure") {
        judged++; cur_red++
        if (cur_red > max_red) max_red = cur_red
      } else if (c == "cancelled" || c == "none") {
        never++; cur_red = 0
      } else {
        printf "ERROR: invalid conclusion \"%s\" at line %d\n", c, NR > "/dev/stderr"
        bad = 1; exit 2
      }
    }
    END {
      if (bad) exit 2
      if (commits == 0) {
        printf "ERROR: empty input\n" > "/dev/stderr"
        exit 2
      }
      med = 0
      if (green > 0) {
        for (i = 2; i <= green; i++) {
          v = succ[i]; j = i - 1
          while (j >= 1 && succ[j] > v) {
            succ[j + 1] = succ[j]; j--
          }
          succ[j + 1] = v
        }
        if (green % 2 == 1) {
          med = succ[(green + 1) / 2]
        } else {
          med = int((succ[green / 2] + succ[green / 2 + 1]) / 2)
        }
      }
      printf "{\"date\":\"%s\",\"commits\":%d,\"judged\":%d,\"green_judged\":%d,\"never_judged\":%d,\"longest_red_stretch\":%d,\"median_time_to_green_s\":%d}\n",
        day, commits, judged, green, never, max_red, med
    }
  ' "$tsv_file"
}

run_self_test() {
  local tmpdir
  tmpdir=$(mktemp -d)
  trap 'if [ -n "${tmpdir:-}" ] && [ "$tmpdir" != "/" ]; then rm -rf "${tmpdir:?}"; fi' EXIT

  # (a) Planted red day: longest_red_stretch >= 2, green_judged < judged
  cat > "$tmpdir/red.tsv" <<'EOF'
aaa111	success	100
bbb222	failure	50
ccc333	failure	60
ddd444	success	200
EOF
  local out_a
  out_a=$(compute_day "2026-12-17" "$tmpdir/red.tsv")
  case "$out_a" in
    *'"longest_red_stretch":2'*'"median_time_to_green_s":150'*) ;;
    *) printf 'FAIL (a) unexpected output: %s\n' "$out_a" >&2; exit 1 ;;
  esac
  case "$out_a" in
    *'"judged":4'*'"green_judged":2'*) ;;
    *) printf 'FAIL (a) judged/green_judged mismatch: %s\n' "$out_a" >&2; exit 1 ;;
  esac

  # (b) Planted cancelled-only commit: judged=0, never_judged=1
  printf 'eee555\tcancelled\t10\n' > "$tmpdir/cancelled.tsv"
  local out_b
  out_b=$(compute_day "2026-12-17" "$tmpdir/cancelled.tsv")
  case "$out_b" in
    *'"judged":0'*'"never_judged":1'*) ;;
    *) printf 'FAIL (b) unexpected output: %s\n' "$out_b" >&2; exit 1 ;;
  esac

  # (c) Anti-vacuity: empty file exits rc=2
  : > "$tmpdir/empty.tsv"
  local rc_c=0
  compute_day "2026-12-17" "$tmpdir/empty.tsv" 2>/dev/null || rc_c=$?
  if [ "$rc_c" -ne 2 ]; then
    printf 'FAIL (c) expected rc=2 for empty file, got %d\n' "$rc_c" >&2
    exit 1
  fi

  # (d) Malformed conclusion exits rc=2
  printf 'fff666\tbogus\t10\n' > "$tmpdir/bad.tsv"
  local rc_d=0
  compute_day "2026-12-17" "$tmpdir/bad.tsv" 2>/dev/null || rc_d=$?
  if [ "$rc_d" -ne 2 ]; then
    printf 'FAIL (d) expected rc=2 for malformed conclusion, got %d\n' "$rc_d" >&2
    exit 1
  fi

  printf 'PASS: main_health_ledger.sh self-test (4/4 assertions)\n'
}

main() {
  if [ "$#" -eq 1 ] && [ "$1" = "--self-test" ]; then
    run_self_test
  elif [ "$#" -eq 3 ] && [ "$1" = "--day" ]; then
    compute_day "$2" "$3"
  else
    usage
  fi
}

main "$@"
