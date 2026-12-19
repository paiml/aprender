#!/usr/bin/env bash
# PV-ENT-04: TCB Isolation Gate for `aprender-contracts` (Rattle `trusted.bzl`).
# Asserts `aprender-contracts` never depends on Tier-2 runtimes (ffmpeg/wgpu/bollard/chromium/pyo3).
set -euo pipefail

FORBIDDEN_REGEX='^(ffmpeg|ffmpeg-next|ffmpeg-sys|wgpu|wgpu-core|wgpu-hal|bollard|chromiumoxide|headless_chrome|pyo3|pyo3-ffi|rustpython)([@ -]|$)'
TARGET_PKG="aprender-contracts"

check_metadata_json() {
  local json_file="$1"
  [[ -s "$json_file" ]] || { echo "FAIL: missing or empty metadata JSON: $json_file" >&2; return 2; }
  local pkg_id
  pkg_id="$(jq -r --arg name "$TARGET_PKG" '.packages[] | select(.name == $name) | .id' "$json_file" | head -n 1)"
  [[ -n "$pkg_id" ]] || { echo "FAIL: anti-vacuity — '$TARGET_PKG' not found in metadata" >&2; return 2; }

  local deps dep_count violations=""
  deps="$(jq -r --arg root "$pkg_id" '
    (.resolve.nodes | map({key: .id, value: (.deps | map(.pkg))}) | from_entries) as $adj |
    def walk($s; $q): if ($q|length)==0 then $s else ($q[0]) as $c | ($q[1:]) as $r |
      if ($s|has($c)) then walk($s; $r) else walk($s+{($c):true}; $r+($adj[$c]//[])) end end;
    walk({}; [$root]) | keys[]' "$json_file")"
  dep_count="$(printf '%s\n' "$deps" | sed '/^$/d' | wc -l | tr -d ' ')"
  [[ "$dep_count" -ge 2 ]] || { echo "FAIL: anti-vacuity — closure has only $dep_count node(s)" >&2; return 2; }

  while IFS= read -r nid; do
    [[ -z "$nid" ]] && continue
    local pname
    pname="$(jq -r --arg id "$nid" '.packages[] | select(.id == $id) | .name' "$json_file" | head -n 1)"
    [[ "$pname" =~ $FORBIDDEN_REGEX ]] && violations="${violations}  - ${pname} (${nid})"$'\n'
  done <<< "$deps"

  if [[ -n "$violations" ]]; then
    echo "FAIL: PV-ENT-04 TCB isolation violated by forbidden Tier-2 crate(s):" >&2
    printf '%s' "$violations" >&2
    return 1
  fi
  echo "PASS: PV-ENT-04 TCB isolation verified ($dep_count nodes, 0 forbidden Tier-2 deps)"
}

run_self_test() {
  local d
  d="$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp/noah}/pv-tcb-st.XXXXXX")"
  trap 'rm -rf -- "'"$d"'"' RETURN
  printf '{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"b","name":"sha2"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]}]}}\n' >"$d/clean.json"
  printf '{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"m","name":"mid"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"m"}]},{"id":"m","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}\n' >"$d/wgpu.json"
  printf '{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg-next"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}\n' >"$d/ffmpeg.json"
  printf '{"packages":[],"resolve":{"nodes":[]}}\n' >"$d/empty.json"

  check_metadata_json "$d/clean.json" >/dev/null 2>&1 || { echo "SELF-TEST FAIL: clean rejected" >&2; return 1; }
  ! check_metadata_json "$d/wgpu.json" >/dev/null 2>&1 || { echo "SELF-TEST FAIL: wgpu missed" >&2; return 1; }
  ! check_metadata_json "$d/ffmpeg.json" >/dev/null 2>&1 || { echo "SELF-TEST FAIL: ffmpeg missed" >&2; return 1; }
  ! check_metadata_json "$d/empty.json" >/dev/null 2>&1 || { echo "SELF-TEST FAIL: empty missed" >&2; return 1; }
  echo "SELF-TEST PASS: all 4 TCB isolation cases verified"
}

main() {
  case "${1:-}" in
    --self-test) run_self_test ;;
    --metadata-file) [[ -n "${2:-}" ]] || { echo "Usage: $0 [--self-test | --metadata-file PATH]" >&2; exit 2; }; check_metadata_json "$2" ;;
    "")
      local tmp
      tmp="$(mktemp "${TMPDIR:-/mnt/nvme-raid0/tmp/noah}/pv-tcb-meta.XXXXXX.json")"
      trap 'rm -f -- "'"$tmp"'"' EXIT
      cargo metadata --format-version 1 >"$tmp"
      check_metadata_json "$tmp"
      ;;
    *) echo "Usage: $0 [--self-test | --metadata-file PATH]" >&2; exit 2 ;;
  esac
}
main "$@"
