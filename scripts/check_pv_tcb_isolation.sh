#!/usr/bin/env bash
# PV-ENT-04: TCB Isolation Gate for `aprender-contracts` (zero Tier-2 runtimes in dep closure).
set -euo pipefail
FORBIDDEN_REGEX='\A(ffmpeg|wgpu|naga|bollard|chromiumoxide|headless_chrome|pyo3|rustpython|gstreamer|cudarc|vulkano|ash|tch|candle)[0-9]*(_.*)?\z'
TARGET_PKG='aprender-contracts'
check_metadata_stream() {
  local json_text; json_text="$(cat)"
  [[ -n "$json_text" ]] || { echo "FAIL: missing or empty metadata JSON" >&2; return 2; }
  local report
  report="$(printf '%s\n' "$json_text" | jq -rs --arg name "$TARGET_PKG" --arg pat "$FORBIDDEN_REGEX" '
    def norm: ascii_downcase | gsub("-"; "_");
    if length != 1 or (.[0] | type) != "object" then "BAD_DOC"
    else .[0] |
      if (.packages | type) != "array" or (.resolve.nodes | type) != "array" then "BAD_SCHEMA"
      elif (.packages | any((.id | type) != "string" or (.name | type) != "string" or ((.name | test("\\A[A-Za-z][A-Za-z0-9_-]*\\z")) | not))) then "BAD_PKG"
      elif (.packages | map(.id) | (length != (unique | length))) or (.resolve.nodes | map(.id) | (length != (unique | length))) then "DUP_ID"
      else
        (.packages | map({key: .id, value: .name}) | from_entries) as $names |
        (.packages | map(select((.name | norm) == ($name | norm)) | .id)) as $roots |
        if ($roots | length) == 0 then "EMPTY_ROOT"
        else
          (.resolve.nodes | map({key: .id, value: (.deps | map(.pkg))}) | from_entries) as $adj |
          def walk($s; $q): if ($q|length)==0 then $s else ($q[0]) as $c | ($q[1:]) as $r |
            if ($s|has($c)) then walk($s; $r) else walk($s+{($c):true}; $r+($adj[$c]//[])) end end;
          (walk({}; $roots) | keys) as $nodes |
          if ($nodes | any(($names[.] | type) != "string")) then "MISSING_PKG"
          elif ($nodes | any(($adj[.] | type) != "array")) then "MISSING_RESOLVE"
          elif ($nodes | length) < 2 then "SMALL_CLOSURE"
          else
            ($nodes | map($names[.] | norm) | map(select(test($pat)))) as $bad |
            if ($bad | length) > 0 then "BAD:" + ($bad | join(","))
            else "OK:" + (($nodes | length) | tostring)
            end
          end
        end
      end
    end')"
  if [[ "$report" =~ ^OK:[0-9]+$ ]]; then echo "PASS: PV-ENT-04 TCB isolation verified (${report#OK:} nodes, 0 forbidden Tier-2 deps)"
  elif [[ "$report" == BAD:* ]]; then echo "FAIL: PV-ENT-04 TCB isolation violated by: ${report#BAD:}" >&2; return 1
  else echo "FAIL: anti-vacuity — $report" >&2; return 2; fi
}

run_self_test() {
  local clean='{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"b","name":"sha2"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]}]}}'
  printf '%s\n' "$clean" | check_metadata_stream >/dev/null 2>&1 || { echo "SELF-TEST FAIL: clean rejected" >&2; return 1; }
  local row exp_rc exp_tok payload out count=1 rc=0
  for row in \
    '1|violated by: wgpu|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"m","name":"mid"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"m"}]},{"id":"m","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '1|violated by: wgpu_types|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"wgpu-types"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '1|violated by: wgpu|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"WGPU"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '1|violated by: ffmpeg_next|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg-next"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}' \
    '1|violated by: ffmpeg_sys_next|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg-sys-next"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}' \
    '1|violated by: ffmpeg7_sys|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"f","name":"ffmpeg7-sys"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"f"}]},{"id":"f","deps":[]}]}}' \
    '1|violated by: headless_chrome|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"h","name":"headless-chrome"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"h"}]},{"id":"h","deps":[]}]}}' \
    '1|violated by: headless_chrome|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"h","name":"HEADLESS-CHROME"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"h"}]},{"id":"h","deps":[]}]}}' \
    '1|violated by: headless_chrome_sys|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"h","name":"headless-chrome-sys"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"h"}]},{"id":"h","deps":[]}]}}' \
    '1|violated by: wgpu|{"packages":[{"id":"a1","name":"aprender-contracts"},{"id":"a2","name":"aprender-contracts"},{"id":"b","name":"sha2"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a1","deps":[{"pkg":"b"}]},{"id":"a2","deps":[{"pkg":"w"}]},{"id":"b","deps":[]},{"id":"w","deps":[]}]}}' \
    '1|violated by: wgpu|{"packages":[{"id":"a1","name":"aprender-contracts"},{"id":"a2","name":"aprender_contracts"},{"id":"b","name":"sha2"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a1","deps":[{"pkg":"b"}]},{"id":"a2","deps":[{"pkg":"w"}]},{"id":"b","deps":[]},{"id":"w","deps":[]}]}}' \
    '2|BAD_PKG|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"_wgpu"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '2|BAD_PKG|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"-wgpu_x"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '2|MISSING_PKG|{"packages":[{"id":"a","name":"aprender-contracts"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"ghost"}]},{"id":"ghost","deps":[]}]}}' \
    '2|MISSING_RESOLVE|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"m","name":"mid"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"m"}]}]}}' \
    $'2|BAD_DOC|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"b","name":"sha2"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]}]}}\n{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"wgpu"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '2|DUP_ID|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"wgpu"},{"id":"b","name":"sha2"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]},{"id":"w","deps":[]}]}}' \
    '2|DUP_ID|{"packages":[{"id":"a","name":"wgpu"},{"id":"a","name":"aprender-contracts"},{"id":"b","name":"sha2"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]}]}}' \
    '2|BAD_PKG|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"w","name":"wgpu "}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"w"}]},{"id":"w","deps":[]}]}}' \
    '2|BAD_PKG|{"packages":[{"id":"a","name":"aprender-contracts"},{"id":"b","name":"sha2\n"}],"resolve":{"nodes":[{"id":"a","deps":[{"pkg":"b"}]},{"id":"b","deps":[]}]}}' \
    '2|EMPTY_ROOT|{"packages":[],"resolve":{"nodes":[]}}'; do
    exp_rc="${row%%|*}"; row="${row#*|}"; exp_tok="${row%%|*}"; payload="${row#*|}"
    rc=0; out="$(printf '%s\n' "$payload" | check_metadata_stream 2>&1)" || rc=$?
    [[ "$rc" -eq "$exp_rc" && "$out" == *"$exp_tok"* ]] || { echo "SELF-TEST FAIL: want rc=$exp_rc tok=$exp_tok got rc=$rc out=$out" >&2; return 1; }
    count=$((count + 1))
  done
  (( count == 22 )) || { echo "SELF-TEST FAIL: expected 22 cases got $count" >&2; return 1; }
  echo "SELF-TEST PASS: all $count TCB isolation cases verified"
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
