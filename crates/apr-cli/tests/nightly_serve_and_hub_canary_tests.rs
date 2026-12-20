use std::path::PathBuf;
use std::process::Command;

const SETUP: &str = r#"
set -euo pipefail
WR="${TMPDIR:-/mnt/nvme-raid0/tmp}"; install -d "$WR"
W="$(mktemp -d "$WR/serve-test-XXXXXX")"
cleanup() { [ -n "${W:-}" ] && [ "$W" != "/" ] && [ -d "$W" ] && { find "$W" -mindepth 1 -delete 2>/dev/null || true; rmdir "$W" 2>/dev/null || true; }; }
trap cleanup EXIT
FA="$W/apr.sh"; FC="$W/curl.sh"; FV="$W/vram.sh"; FSYS="$W/systemd.sh"; FUNSH="$W/unshare.sh"
cat > "$FA" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  serve) rf=""; ng=0; shift
    while [ $# -gt 0 ]; do case "$1" in --ready-file) rf="$2"; shift 2 ;; --no-cuda-graph) ng=1; shift ;; *) shift ;; esac; done
    if [ "${MOCK_NO_READY:-0}" != "1" ]; then
      if [ "${MOCK_BAD_READY:-0}" = "1" ]; then echo '{}' > "$rf"
      else printf '{"url":"http://127.0.0.1:18081"}\n' > "$rf"; fi
    fi
    printf '%d\n' "$ng" > "${MOCK_STATE}/ng"; sleep 30 & wait ;;
  chat|code|mcp)
    [ "${MOCK_CLIENT_FAIL:-0}" = "1" ] && [ "$1" = "code" ] && exit 1
    [ "${1}" != "mcp" ] || [ "${MOCK_DROP_REQ:-0}" != "1" ] && : > "${MOCK_STATE}/req_${1}"
    [ "${MOCK_EXTRA_REQ:-0}" = "1" ] && : > "${MOCK_STATE}/req_extra"
    exit 0 ;;
  pull) [ "${MOCK_PULL_FAIL:-0}" = "1" ] && exit 1; exit 0 ;;
  run|inspect|"eval") [ "${MOCK_OFFLINE_FAIL:-0}" = "1" ] && [ "$1" = "inspect" ] && exit 1; exit 0 ;;
esac
EOF
cat > "$FC" <<'EOF'
#!/usr/bin/env bash
case "${!#}" in
  */health) [ "${MOCK_HEALTH_FAIL:-0}" = "1" ] && exit 1; echo "ok" ;;
  */metrics)
    r="$(find "${MOCK_STATE}" -maxdepth 1 -name 'req_*' | wc -l)"
    ng="$(cat "${MOCK_STATE}/ng" 2>/dev/null || echo 0)"
    printf 'apr_requests_total %d\napr_cuda_graph_replays_total %d\n' "$r" $(( ng == 1 ? 0 : r * 4 )) ;;
esac
EOF
cat > "$FV" <<'EOF'
#!/usr/bin/env bash
n="$(cat "${MOCK_STATE}/vc" 2>/dev/null || echo 0)"; printf '%d\n' $((n + 1)) > "${MOCK_STATE}/vc"
[ "$n" -eq 0 ] && echo "${MOCK_VRAM_BEFORE:-10000}" || echo "${MOCK_VRAM_AFTER:-10250}"
EOF
cat > "$FSYS" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${SYS_ARGV_LOG}"
while [ $# -gt 0 ]; do [ "$1" = "--" ] && { shift; break; }; shift; done
exec "$@"
EOF
cat > "$FUNSH" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${UNSH_ARGV_LOG}"
while [ $# -gt 0 ]; do [ "$1" = "--" ] && { shift; break; }; shift; done
exec "$@"
EOF
chmod +x "$FA" "$FC" "$FV" "$FSYS" "$FUNSH"
M="$W/m.gguf"; : > "$M"; TRAPS=0
assert_fail_rc() {
  local want_rc="$1" nm="$2" ex="$3"; shift 3
  local st="$W/st-$nm" out="" rc=0; install -d "$st"
  out="$(env MOCK_STATE="$st" APR_BIN="$FA" SERVE_CURL_BIN="$FC" SERVE_VRAM_CMD="$FV" SERVE_SCOPE_MODE=direct HUB_UNSHARE_MODE=direct SERVE_READY_POLLS=2 "$@" 2>&1)" || rc=$?
  if [ "$rc" -ne "$want_rc" ] || ! grep -Fq "$ex" <<<"$out"; then
    echo "HARNESS_BROKEN: trap '$nm' rc=$rc (want $want_rc) expected='$ex' got='$out'" >&2; exit 1
  fi
  TRAPS=$((TRAPS + 1))
}
"#;

fn run_case(body: &str, expect_stdout: &str) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let canary = root.join("scripts/nightly_serve_and_hub_canary.sh");
    assert!(canary.is_file(), "missing {}", canary.display());
    let full = format!("{SETUP}\n{body}");
    let out = Command::new("bash")
        .arg("-c")
        .arg(&full)
        .env("CANARY", &canary)
        .output()
        .expect("spawn bash");
    assert!(
        out.status.success(),
        "failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(expect_stdout), "{stdout}");
}

#[test]
fn nightly_serve_and_hub_canary_failure_traps() {
    run_case(
        r#"
assert_fail_rc 2 "usage-bogus" "ERROR: unknown arg: --bogus" bash "$CANARY" --bogus
assert_fail_rc 1 "bad-out" "INVALID_OUT_DIR" bash "$CANARY" --model "$M" --out "../escape"
assert_fail_rc 1 "missing-model" "MISSING_MODEL" bash "$CANARY" --out "$W/o0"
assert_fail_rc 1 "ready-timeout" "SERVE_READY_TIMEOUT" env MOCK_NO_READY=1 bash "$CANARY" --model "$M" --out "$W/o-rt"
assert_fail_rc 1 "missing-endpoint" "MISSING_ENDPOINT" env MOCK_BAD_READY=1 bash "$CANARY" --model "$M" --out "$W/o-me"
assert_fail_rc 1 "health-fail" "HEALTH_CHECK_FAILED" env MOCK_HEALTH_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-hf"
assert_fail_rc 1 "client-fail" "CONCURRENT_CLIENT_FAILED" env MOCK_CLIENT_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-cf"
assert_fail_rc 1 "pull-fail" "HUB_LOCAL_PULL_FAILED" env MOCK_PULL_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-pf"
assert_fail_rc 1 "offline-fail" "OFFLINE_FAILED: inspect" env MOCK_OFFLINE_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-of"
assert_fail_rc 1 "unshare-fail" "OFFLINE_UNSHARE_FAILED: inspect" env HUB_UNSHARE_MODE=unshare HUB_UNSHARE_BIN="$FUNSH" UNSH_ARGV_LOG="$W/u-fail.log" MOCK_OFFLINE_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-uf"
assert_fail_rc 1 "no-cuda-graph" "NO_CUDA_GRAPH_REPLAYS" bash "$CANARY" --model "$M" --out "$W/o1" --inject-no-cuda-graph
assert_fail_rc 1 "vram-301pct" "VRAM_DELTA_EXCEEDED" env MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER=10301 bash "$CANARY" --model "$M" --out "$W/o2"
assert_fail_rc 1 "vram-neg" "VRAM_DECREASED_DURING_WINDOW" env MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER=8000 bash "$CANARY" --model "$M" --out "$W/o11"
assert_fail_rc 1 "vram0-zero" "INVALID_VRAM0" env MOCK_VRAM_BEFORE=0 bash "$CANARY" --model "$M" --out "$W/o3"
assert_fail_rc 1 "vram1-zero" "INVALID_VRAM1" env MOCK_VRAM_AFTER=0 bash "$CANARY" --model "$M" --out "$W/o13"
assert_fail_rc 1 "missing-req" "DELTA_REQUESTS_MISMATCH" env MOCK_DROP_REQ=1 bash "$CANARY" --model "$M" --out "$W/o4"
assert_fail_rc 1 "extra-req" "DELTA_REQUESTS_MISMATCH" env MOCK_EXTRA_REQ=1 bash "$CANARY" --model "$M" --out "$W/o12"
for bad_hf in "https://huggingface.co" "http://localhost:@huggingface.co" "http://127.0.0.1:@evil.example" "http://127.0.0.1:80@evil.example" "http://localhost.evil.com" "http://127x0x0x1:8080" "http://localhost:" "http://127.0.0.1:123456" "https://127.0.0.1:8080"; do
  assert_fail_rc 1 "hf-$TRAPS" "NON_LOOPBACK_HF_ENDPOINT" env HF_ENDPOINT="$bad_hf" bash "$CANARY" --model "$M" --out "$W/oh-$TRAPS"
done
echo "SERVE-HUB TRAPS PASS (${TRAPS}/26)"
"#,
        "SERVE-HUB TRAPS PASS (26/26)",
    );
}

#[test]
fn nightly_serve_and_hub_canary_boundaries_and_scope_argv() {
    run_case(
        r#"
for v_ok in 10000 10250 10300; do
  st="$W/st-ok-$v_ok"; install -d "$st"
  got_out="$(env MOCK_STATE="$st" MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER="$v_ok" APR_BIN="$FA" SERVE_CURL_BIN="$FC" SERVE_VRAM_CMD="$FV" SERVE_SCOPE_MODE=direct HUB_UNSHARE_MODE=direct bash "$CANARY" --model "$M" --out "$W/ok-$v_ok")"
  [ "$got_out" = "SERVE-HUB CANARY PASS delta_req=3 delta_graph=12 vram=10000->${v_ok}MB" ] || { echo "bad stdout '$got_out'" >&2; exit 1; }
  want_json="{\"delta_requests\":3,\"delta_cuda_graph_replays\":12,\"vram_before_mb\":10000,\"vram_after_mb\":${v_ok},\"hf_endpoint\":\"http://127.0.0.1:18080\",\"status\":\"PASS\"}"
  [ "$(cat "$W/ok-$v_ok/serve-hub-canary.json")" = "$want_json" ] || { echo "bad json" >&2; exit 1; }
  sha256sum -c "$W/ok-$v_ok/serve-hub-canary.json.sha256" >/dev/null
done
st_su="$W/st-su"; install -d "$st_su"
su_out="$(env MOCK_STATE="$st_su" APR_BIN="$FA" SERVE_CURL_BIN="$FC" SERVE_VRAM_CMD="$FV" SERVE_SCOPE_MODE=systemd SERVE_SYSTEMD_RUN_BIN="$FSYS" SYS_ARGV_LOG="$W/sys.log" HUB_UNSHARE_MODE=unshare HUB_UNSHARE_BIN="$FUNSH" UNSH_ARGV_LOG="$W/unsh.log" bash "$CANARY" --model "$M" --out "$W/ok-su")"
[ "$su_out" = "SERVE-HUB CANARY PASS delta_req=3 delta_graph=12 vram=10000->10250MB" ] || { echo "bad su stdout" >&2; exit 1; }
grep -q -- "--user --scope --collect -p MemoryMax=20G -p MemorySwapMax=0 -p RuntimeMaxSec=900 --" "$W/sys.log"
[ "$(grep -c -- '^-rn -- ' "$W/unsh.log")" -eq 3 ]
echo "SERVE-HUB BOUNDARIES PASS"
"#,
        "SERVE-HUB BOUNDARIES PASS",
    );
}
