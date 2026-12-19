#!/usr/bin/env bash
# PV-ENT-04: TCB Isolation Gate for `aprender-contracts` (Rattle `trusted.bzl`).
# Asserts `aprender-contracts` never depends on Tier-2 runtimes (ffmpeg/wgpu/bollard/chromium/pyo3).
set -euo pipefail

FORBIDDEN_REGEX='^(ffmpeg|wgpu|naga|bollard|chromiumoxide|headless_chrome|pyo3|rustpython|gstreamer|cudarc|vulkano|ash|tch|candle)[0-9]*(_.*)?$'
TARGET_PKG='aprender-contracts'

check_metadata_stream() {
  local json_text
  json_text="$(cat)"
  if [[ -z "$json_text" ]]; then
    echo "FAIL: missing or empty metadata JSON" >&2
    return 2
  fi
  local report
  report="$(printf '%s\n' "$json_text" | jq -r --arg name "$TARGET_PKG" --arg pat "$FORBIDDEN_REGEX" '
    (.packages | map({key: .id, value: .name}) | from_entries) as $names |
    (.packages | map(select(.name == $name) | .id)) as $roots |
    if ($roots | length) == 0 then "EMPTY_ROOT"
    else
      (.resolve.nodes | map({key: .id, value: (.deps | map(.pkg))}) | from_entries) as $adj |
      def walk($s; $q): if ($q|length)==0 then $s else ($q[0]) as $c | ($q[1:]) as $r |
        if ($s|has($c)) then walk($s; $r) else walk($s+{($c):true}; $r+($adj[$c]//[])) end end;
      (walk({}; $roots) | keys) as $nodes |
      ($nodes | map(($names[.] // "") | gsub("-"; "_")) | map(select(test($pat; "i")))) as $bad |
      if ($nodes | length) < 2 then "SMALL_CLOSURE"
      elif ($bad | length) > 0 then "BAD:" + ($bad | join(","))
      else "OK:" + (($nodes | length) | tostring)
      end
    end')"
  case "$report" in
    OK:*) echo "PASS: PV-ENT-04 TCB isolation verified (${report#OK:} nodes, 0 forbidden Tier-2 deps)" ;;
    BAD:*) echo "FAIL: PV-ENT-04 TCB isolation violated by: ${report#BAD:}" >&2; return 1 ;;
    *) echo "FAIL: anti-vacuity — $report" >&2; return 2 ;;
  esac
}

run_self_test() {
  local clean='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"b","name":"sha2"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]}]}}'
  local wgpu='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"m","name":"mid"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"m"}]},{"id":"m","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}'
  local ffmpeg='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg-next"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}'
  local wgpu_types='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"wgpu-types"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}'
  local ffmpeg_sys_next='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg-sys-next"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}'
  local wgpu_upper='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"WGPU"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}'
  local ffmpeg7='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg7-sys"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}'
  local hc_dash='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"h","name":"headless-chrome"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"h"}]},{"id":"h","deps":[]}]}}'
  local hc_upper='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"h","name":"HEADLESS-CHROME"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"h"}]},{"id":"h","deps":[]}]}}'
  local hc_sys='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"h","name":"headless-chrome-sys"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"h"}]},{"id":"h","deps":[]}]}}'
  local dup_root='{"packages":[{"id":"a1","name":"aprender-contracts"},{"id":"a2","name":"aprender-contracts"},{"id":"b","name":"sha2"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a1","deps":[{"pkg":"b"}]},{"id":"a2","deps":[{"pkg":"w"}]},{"id":"b","deps":[]},{"id":"w","deps":[]}]}}'
  local empty='{"packages":[],"resolve":{"nodes":[]}}'

  printf '%s\n' "$clean" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: clean rejected" >&2; return 1; }
  ! printf '%s\n' "$wgpu" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: wgpu missed" >&2; return 1; }
  ! printf '%s\n' "$wgpu_types" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: wgpu-types missed" >&2; return 1; }
  ! printf '%s\n' "$wgpu_upper" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: WGPU missed" >&2; return 1; }
  ! printf '%s\n' "$ffmpeg" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: ffmpeg missed" >&2; return 1; }
  ! printf '%s\n' "$ffmpeg_sys_next" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: ffmpeg-sys-next missed" >&2; return 1; }
  ! printf '%s\n' "$ffmpeg7" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: ffmpeg7-sys missed" >&2; return 1; }
  ! printf '%s\n' "$hc_dash" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: headless-chrome missed" >&2; return 1; }
  ! printf '%s\n' "$hc_upper" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: HEADLESS-CHROME missed" >&2; return 1; }
  ! printf '%s\n' "$hc_sys" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: headless-chrome-sys missed" >&2; return 1; }
  ! printf '%s\n' "$dup_root" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: dup_root missed" >&2; return 1; }
  ! printf '%s\n' "$empty" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: empty missed" >&2; return 1; }
  echo "SELF-TEST PASS: all 12 TCB isolation cases verified"
}

main() {
  case "${1:-}" in
    --self-test) run_self_test ;;
    --metadata-file) [[ -n "${2:-}" && -r "${2:-}" ]] || { echo "Usage: $0 [--self-test | --metadata-file PATH]" >&2; exit 2; }; check_metadata_stream <"$2" ;;
    "") cargo metadata --format-version 1 | check_metadata_stream ;;
    *) echo "Usage: $0 [--self-test | --metadata-file PATH]" >&2; exit 2 ;;
  esac
}
main "$@"
