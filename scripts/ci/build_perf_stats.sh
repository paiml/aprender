#!/usr/bin/env bash
# BUILD-PERF-002 (BP-06): record UTC phase marks and print one build-perf stats block.
# Usage: build_perf_stats.sh <mark NAME [FILE] | report [FILE] | --help | --self-test>
# Operational verbs always exit 0; unreadable metrics emit `not_measured` + reason.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_MARKS="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/build-perf-marks.txt"
usage() { printf 'usage: build_perf_stats.sh <mark NAME [FILE] | report [FILE] | --help | --self-test>\n'; }
marks_path() { printf '%s' "${1:-${BUILD_PERF_MARKS_FILE:-$DEFAULT_MARKS}}"; }
emit_or_nm() { if [ -n "$2" ]; then printf '%s: %s\n' "$1" "$2"; else printf '%s: not_measured (%s)\n' "$1" "$3"; fi; }

cg_reason() {
  if [ ! -d "$1" ]; then printf 'cgroup dir absent (%s)' "$1"
  elif [ ! -e "$1/$2" ]; then printf '%s absent' "$2"
  else printf '%s unreadable' "$2"; fi
}

cmd_mark() {
  local name="${1:-}" marks_log
  [ -n "$name" ] || { printf 'build_perf_stats: mark not_measured: missing mark name\n' >&2; return 0; }
  marks_log="$(marks_path "${2:-}")"
  mkdir -p -- "$(dirname -- "$marks_log")" 2>/dev/null
  printf '%s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$name" >> "$marks_log" 2>/dev/null \
    || printf 'build_perf_stats: mark not_measured: cannot write %s\n' "$marks_log" >&2
  return 0
}

report_sccache() {
  local bin="${SCCACHE_BIN:-sccache}" out
  if ! command -v -- "$bin" >/dev/null 2>&1; then printf 'sccache: absent\n'; return 0; fi
  if out="$("$bin" --show-stats 2>&1)"; then
    printf 'sccache:\n'
    if [ -n "$out" ]; then sed 's/^/  /' <<< "$out"
    else printf '  not_measured (sccache --show-stats empty)\n'; fi
  else printf 'sccache: not_measured (sccache --show-stats failed)\n'; fi
}

report_cgroup() {
  local cg="${BUILD_PERF_CGROUP_DIR:-/sys/fs/cgroup}" u="" t="" mp="" r
  if [ -r "$cg/cpu.stat" ]; then
    u="$(awk '$1 == "usage_usec" { print $2; exit }' "$cg/cpu.stat" 2>/dev/null || true)"
    t="$(awk '$1 == "throttled_usec" { print $2; exit }' "$cg/cpu.stat" 2>/dev/null || true)"
    emit_or_nm "cpu.stat.usage_usec" "$u" "usage_usec missing in cpu.stat"
    emit_or_nm "cpu.stat.throttled_usec" "$t" "throttled_usec missing in cpu.stat"
  else
    r="$(cg_reason "$cg" "cpu.stat")"
    emit_or_nm "cpu.stat.usage_usec" "" "$r"
    emit_or_nm "cpu.stat.throttled_usec" "" "$r"
  fi
  if [ -r "$cg/memory.peak" ]; then
    mp="$(awk 'NF { print $1; exit }' "$cg/memory.peak" 2>/dev/null || true)"
    emit_or_nm "memory.peak" "$mp" "memory.peak empty"
  else emit_or_nm "memory.peak" "" "$(cg_reason "$cg" "memory.peak")"; fi
}

report_nproc() {
  local bin="${NPROC_BIN:-nproc}" nc=""
  if command -v -- "$bin" >/dev/null 2>&1 && nc="$("$bin" 2>/dev/null)"; then emit_or_nm "nproc" "$nc" "nproc empty"
  else emit_or_nm "nproc" "" "nproc unavailable or failed"; fi
}

report_linker() {
  local cand="" resolved=""
  cand="$(env | awk -F= '/^CARGO_TARGET_.*_LINKER=/ && $2 != "" { print $2; exit }' 2>/dev/null || true)"
  if [ -z "$cand" ] && [ -n "${RUSTFLAGS:-}" ]; then
    cand="$(awk '{for(i=1;i<=NF;i++){if($i~/^-Clinker=/){sub(/^-Clinker=/,"",$i);print $i;exit}
      if($i=="-C"&&i<NF&&$(i+1)~/^linker=/){sub(/^linker=/,"",$(i+1));print $(i+1);exit}
      if($i~/-fuse-ld=/){sub(/^.*-fuse-ld=/,"",$i);print $i;exit}}}' <<< "$RUSTFLAGS" 2>/dev/null || true)"
  fi
  [ -n "$cand" ] || cand="${LD:-}"
  if [ -n "$cand" ]; then
    [ "$cand" != "lld" ] || cand="ld.lld"
    resolved="$(command -v -- "$cand" 2>/dev/null || true)"
    emit_or_nm "linker" "$resolved" "configured linker not found: $cand"
    return 0
  fi
  for cand in ld.lld mold lld ld; do
    if resolved="$(command -v -- "$cand" 2>/dev/null)"; then printf 'linker: %s\n' "$resolved"; return 0; fi
  done
  emit_or_nm "linker" "" "no linker found on PATH"
}

report_marks() {
  local file; file="$(marks_path "${1:-}")"
  if [ -r "$file" ] && [ -s "$file" ]; then
    printf 'marks:\n'
    sed 's/^/  /' "$file" 2>/dev/null || printf '  not_measured (cannot read %s)\n' "$file"
  elif [ ! -e "$file" ]; then emit_or_nm "marks" "" "marks file absent: $file"
  elif [ ! -r "$file" ]; then emit_or_nm "marks" "" "marks file unreadable: $file"
  else emit_or_nm "marks" "" "no marks recorded"; fi
}

cmd_report() {
  printf 'BUILD-PERF-002 begin\n'
  report_sccache; report_cgroup; report_nproc; report_linker; report_marks "${1:-}"
  printf 'BUILD-PERF-002 end\n'
}

case "${1:-}" in
  --help|-h) usage; exit 0 ;;
  --self-test) exec bash "$HERE/build_perf_stats_test.sh" ;;
  mark) shift; cmd_mark "${1:-}" "${2:-}" ;;
  report) shift; cmd_report "${1:-}" ;;
  *) usage >&2; exit 0 ;;
esac
