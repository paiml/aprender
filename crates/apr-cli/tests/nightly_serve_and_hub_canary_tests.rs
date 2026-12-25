use std::path::PathBuf;
use std::process::Command;

const SETUP: &str = r#"
set -euo pipefail
WR="${TMPDIR:-/var/tmp}"; [ -d "$WR" ] || install -d "$WR"
W="$(mktemp -d "$WR/serve-test-XXXXXX")"
cleanup() { [ -n "${W:-}" ] && [ "$W" != "/" ] && [ -d "$W" ] && { find "$W" -mindepth 1 -delete 2>/dev/null || true; rmdir "$W" 2>/dev/null || true; }; }
trap cleanup EXIT
FA="$W/apr.sh"; FC="$W/curl.sh"; FV="$W/vram.sh"; FSYS="$W/systemd.sh"; FUNSH="$W/unshare.sh"
cat > "$FA" <<'EOF'
#!/usr/bin/env bash
[ -n "${MOCK_ARGV_LOG:-}" ] && printf 'HF=%s %s\n' "${HF_ENDPOINT:-}" "$*" >> "$MOCK_ARGV_LOG"
case "${1:-}" in
  serve)
    [ -n "${MOCK_SRV_PID_FILE:-}" ] && printf '%s\n' "$$" > "$MOCK_SRV_PID_FILE"
    [ -n "${MOCK_SRV_REAP_FILE:-}" ] && trap 'sleep 0.1; : > "$MOCK_SRV_REAP_FILE"; exit 0' TERM
    rf=""; ng=0; saw_run=0; saw_port0=0; shift
    while [ $# -gt 0 ]; do
      case "$1" in
        run) saw_run=1; shift ;;
        --port) [ "${2:-}" = "0" ] && saw_port0=1; shift 2 ;;
        --ready-file) rf="$2"; shift 2 ;;
        --no-cuda-graph) ng=1; shift ;;
        *) shift ;;
      esac
    done
    [ "$saw_run" -eq 1 ] && [ "$saw_port0" -eq 1 ] || exit 91
    [ -n "${MOCK_READY_DELAY:-}" ] && sleep "$MOCK_READY_DELAY"
    if [ "${MOCK_NO_READY:-0}" != "1" ]; then
      if [ "${MOCK_BAD_READY:-0}" = "1" ]; then echo '{}' > "$rf"
      else printf '{"url" : "http://127.0.0.1:18081"}\n' > "$rf"; fi
    fi
    printf '%d\n' "$ng" > "${MOCK_STATE}/ng"; sleep 30 & wait ;;
  chat|code|mcp)
    [ "${1}" != "mcp" ] || [ "${MOCK_DROP_REQ:-0}" != "1" ] && : > "${MOCK_STATE}/req_${1}"
    [ "${MOCK_EXTRA_REQ:-0}" = "1" ] && : > "${MOCK_STATE}/req_extra"
    [ "${MOCK_CLIENT_FAIL:-}" = "$1" ] && exit 1
    exit 0 ;;
  pull) [ "${MOCK_PULL_FAIL:-0}" = "1" ] && exit 1; exit 0 ;;
  run|inspect|"eval") [ "${3:-}" = "--offline" ] || exit 96; [ "${MOCK_OFFLINE_FAIL:-}" = "$1" ] && exit 1; exit 0 ;;
esac
EOF
cat > "$FC" <<'EOF'
#!/usr/bin/env bash
[ "$1" = "-fsS" ] || exit 99
case "${!#}" in
  http://127.0.0.1:18081/health) [ "${MOCK_HEALTH_FAIL:-0}" = "1" ] && exit 1; echo "ok" ;;
  http://127.0.0.1:18081/metrics)
    r="$(find "${MOCK_STATE}" -maxdepth 1 -name 'req_*' | wc -l)"
    ng="$(cat "${MOCK_STATE}/ng" 2>/dev/null || echo 0)"
    br="${MOCK_BASE_REQ:-0}"; bg="${MOCK_BASE_GR:-0}"
    tr=$(( br + r )); tg=$(( bg + (ng == 1 ? 0 : r * 4) ))
    if [ "${MOCK_OMIT_METRIC:-0}" = "1" ] && [ "$r" -gt 0 ]; then printf 'apr_cuda_graph_replays_total %d\n' "$tg"
    else printf 'apr_requests_total %d\napr_cuda_graph_replays_total %d\n' "$tr" "$tg"; fi ;;
  *) exit 98 ;;
esac
EOF
cat > "$FV" <<'EOF'
#!/usr/bin/env bash
r="$(find "${MOCK_STATE}" -maxdepth 1 -name 'req_*' | wc -l)"
[ "$r" -ge 3 ] && printf '%s\n' "${MOCK_VRAM_AFTER-10250}" || printf '%s\n' "${MOCK_VRAM_BEFORE-10000}"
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

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_case(body: &str, expect_stdout: &str) {
    let canary = repo_root().join("scripts/nightly_serve_and_hub_canary.sh");
    assert!(canary.is_file(), "missing {}", canary.display());
    let full = format!("{SETUP}\n{body}");
    let out = Command::new("bash")
        .arg("-c")
        .arg(&full)
        .env("CANARY", &canary)
        .env("TMPDIR", std::env::temp_dir())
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
assert_fail_rc 1 "bad-out-dotdot" "FAIL [serve-hub] INVALID_OUT_DIR" bash "$CANARY" --model "$M" --out "../escape"
assert_fail_rc 1 "bad-out-empty" "FAIL [serve-hub] INVALID_OUT_DIR" bash "$CANARY" --model "$M" --out ""
assert_fail_rc 1 "missing-model" "FAIL [serve-hub] MISSING_MODEL" bash "$CANARY" --out "$W/o0"
assert_fail_rc 1 "ready-timeout" "FAIL [serve-hub] SERVE_READY_TIMEOUT" env MOCK_NO_READY=1 bash "$CANARY" --model "$M" --out "$W/o-rt"
assert_fail_rc 1 "missing-endpoint" "FAIL [serve-hub] MISSING_ENDPOINT" env MOCK_BAD_READY=1 bash "$CANARY" --model "$M" --out "$W/o-me"
assert_fail_rc 1 "health-fail" "FAIL [serve-hub] HEALTH_CHECK_FAILED" env MOCK_HEALTH_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-hf"
for c in chat code mcp; do assert_fail_rc 1 "client-$c" "FAIL [serve-hub] CONCURRENT_CLIENT_FAILED" env MOCK_CLIENT_FAIL="$c" bash "$CANARY" --model "$M" --out "$W/o-c-$c"; done
assert_fail_rc 1 "pull-fail" "FAIL [serve-hub] HUB_LOCAL_PULL_FAILED" env MOCK_PULL_FAIL=1 bash "$CANARY" --model "$M" --out "$W/o-pf"
for v in run inspect eval; do assert_fail_rc 1 "off-$v" "FAIL [serve-hub] OFFLINE_FAILED: $v" env MOCK_OFFLINE_FAIL="$v" bash "$CANARY" --model "$M" --out "$W/o-off-$v"; done
assert_fail_rc 1 "unshare-fail" "FAIL [serve-hub] OFFLINE_UNSHARE_FAILED: inspect" env HUB_UNSHARE_MODE=unshare HUB_UNSHARE_BIN="$FUNSH" UNSH_ARGV_LOG="$W/u-fail.log" MOCK_OFFLINE_FAIL=inspect bash "$CANARY" --model "$M" --out "$W/o-uf"
assert_fail_rc 1 "no-cuda-graph" "FAIL [serve-hub] NO_CUDA_GRAPH_REPLAYS" bash "$CANARY" --model "$M" --out "$W/o1" --inject-no-cuda-graph
assert_fail_rc 1 "warm-no-graph" "FAIL [serve-hub] NO_CUDA_GRAPH_REPLAYS: delta=0" env MOCK_BASE_REQ=10 MOCK_BASE_GR=7 bash "$CANARY" --model "$M" --out "$W/o-wg" --inject-no-cuda-graph
assert_fail_rc 1 "omit-metric" "FAIL [serve-hub] DELTA_REQUESTS_MISMATCH: got=0 expected=3" env MOCK_OMIT_METRIC=1 bash "$CANARY" --model "$M" --out "$W/o-om"
assert_fail_rc 1 "vram-301pct" "FAIL [serve-hub] VRAM_DELTA_EXCEEDED" env MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER=10301 bash "$CANARY" --model "$M" --out "$W/o2"
assert_fail_rc 1 "vram-neg" "FAIL [serve-hub] VRAM_DECREASED_DURING_WINDOW" env MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER=8000 bash "$CANARY" --model "$M" --out "$W/o11"
assert_fail_rc 1 "vram0-zero" "FAIL [serve-hub] INVALID_VRAM0: '0'" env MOCK_VRAM_BEFORE=0 bash "$CANARY" --model "$M" --out "$W/o3"
assert_fail_rc 1 "vram0-empty" "FAIL [serve-hub] INVALID_VRAM0: 'empty'" env MOCK_VRAM_BEFORE="" bash "$CANARY" --model "$M" --out "$W/o3e"
assert_fail_rc 1 "vram1-zero" "FAIL [serve-hub] INVALID_VRAM1: '0'" env MOCK_VRAM_AFTER=0 bash "$CANARY" --model "$M" --out "$W/o13"
assert_fail_rc 1 "vram1-empty" "FAIL [serve-hub] INVALID_VRAM1: 'empty'" env MOCK_VRAM_AFTER="" bash "$CANARY" --model "$M" --out "$W/o13e"
assert_fail_rc 1 "missing-req" "FAIL [serve-hub] DELTA_REQUESTS_MISMATCH" env MOCK_DROP_REQ=1 bash "$CANARY" --model "$M" --out "$W/o4"
assert_fail_rc 1 "extra-req" "FAIL [serve-hub] DELTA_REQUESTS_MISMATCH" env MOCK_EXTRA_REQ=1 bash "$CANARY" --model "$M" --out "$W/o12"
for bad_hf in "https://huggingface.co" "http://localhost:@huggingface.co" "http://127.0.0.1:@evil.example" "http://127.0.0.1:80@evil.example" "http://localhost.evil.com" "http://127x0x0x1:8080" "http://localhost:" "http://127.0.0.1:123456" "https://127.0.0.1:8080"; do
  assert_fail_rc 1 "hf-$TRAPS" "FAIL [serve-hub] NON_LOOPBACK_HF_ENDPOINT" env HF_ENDPOINT="$bad_hf" bash "$CANARY" --model "$M" --out "$W/oh-$TRAPS"
done
for bad_um in "off" "unshar" " "; do
  assert_fail_rc 1 "unshare-mode-$TRAPS" "FAIL [serve-hub] INVALID_HUB_UNSHARE_MODE: $bad_um" env HUB_UNSHARE_MODE="$bad_um" bash "$CANARY" --model "$M" --out "$W/ou-$TRAPS"
done
echo "SERVE-HUB TRAPS PASS (${TRAPS}/38)"
"#,
        "SERVE-HUB TRAPS PASS (38/38)",
    );
}

#[test]
fn nightly_serve_and_hub_canary_boundaries_argv_and_fallbacks() {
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

# Unset defaults: APR_BIN=apr, HUB_UNSHARE_MODE=unshare, HUB_UNSHARE_BIN=unshare, SERVE_SYSTEMD_RUN_BIN=systemd-run, nvidia-smi NR==1 + --format, READY_POLLS delay >2 polls, deterministic wait SRV_PID reap
install -d "$W/bin" "$W/tmp-root" "$W/st-full"
cat > "$W/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
[ "$1" = "--query-gpu=memory.used" ] && [ "$2" = "--format=csv,noheader,nounits" ] || exit 97
r="$(find "${MOCK_STATE}" -maxdepth 1 -name 'req_*' | wc -l)"
if [ "$r" -ge 3 ]; then printf '10200\n99999\n'; else printf '10000\n99999\n'; fi
EOF
cp "$FA" "$W/bin/apr"; cp "$FSYS" "$W/bin/systemd-run"; cp "$FUNSH" "$W/bin/unshare"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" > "%s/cargo.log"\n' "$W" > "$W/bin/cargo"
chmod +x "$W/bin/nvidia-smi" "$W/bin/apr" "$W/bin/systemd-run" "$W/bin/unshare" "$W/bin/cargo"
LOG="$W/argv.log"; PIDF="$W/srv.pid"; REAPF="$W/srv.reaped"
PATH="$W/bin:$PATH" env -u APR_BIN -u HUB_UNSHARE_MODE -u HUB_UNSHARE_BIN -u SERVE_SYSTEMD_RUN_BIN -u SERVE_VRAM_CMD -u SERVE_READY_POLLS \
  TMPDIR="$W/tmp-root" MOCK_STATE="$W/st-full" MOCK_ARGV_LOG="$LOG" MOCK_SRV_PID_FILE="$PIDF" MOCK_SRV_REAP_FILE="$REAPF" MOCK_READY_DELAY=0.25 \
  SERVE_CURL_BIN="$FC" SYS_ARGV_LOG="$W/sys.log" UNSH_ARGV_LOG="$W/unsh.log" \
  HF_ENDPOINT="http://localhost:18080/api/v1" bash "$CANARY" --model "$M" --hf-ref "hf://org/custom:Q4@deadbee" --out "$W/ok-full" >/dev/null
if [ ! -f "$REAPF" ]; then echo "SERVER_NOT_REAPED" >&2; exit 1; fi
if kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "SERVER_STILL_ALIVE" >&2; exit 1; fi
if [ -n "$(find "$W/tmp-root" -mindepth 1 -name 'serve-canary-*')" ]; then echo "SCRATCH_LEAKED" >&2; exit 1; fi
if ! grep -Fq '"vram_before_mb":10000,"vram_after_mb":10200' "$W/ok-full/serve-hub-canary.json"; then echo "BAD_NVSMI_VRAM" >&2; exit 1; fi
if ! grep -Fq '"hf_endpoint":"http://localhost:18080/api/v1"' "$W/ok-full/serve-hub-canary.json"; then echo "BAD_HF_EP" >&2; exit 1; fi
for want_l in "HF=http://localhost:18080/api/v1 pull hf://org/custom:Q4@deadbee" "chat --endpoint http://127.0.0.1:18081 --prompt ping" "code --endpoint http://127.0.0.1:18081 -p ping" "mcp --endpoint http://127.0.0.1:18081" "run $M --offline" "inspect $M --offline" "eval $M --offline"; do
  if ! grep -Fq "$want_l" "$LOG"; then echo "MISSING_ARGV: $want_l" >&2; exit 1; fi
done
if ! grep -q -- "--user --scope --collect -p MemoryMax=20G -p MemorySwapMax=0 -p RuntimeMaxSec=900 --" "$W/sys.log"; then echo "BAD_SYS_ARGV" >&2; exit 1; fi
[ "$(grep -c -- '^-rn -- ' "$W/unsh.log")" -eq 3 ]

# Empty HUB_UNSHARE_MODE="" must still default to unshare -rn (kills :- -> -)
install -d "$W/st-empty-unsh"
PATH="$W/bin:$PATH" env -u HUB_UNSHARE_BIN HUB_UNSHARE_MODE="" MOCK_STATE="$W/st-empty-unsh" APR_BIN="$FA" SERVE_CURL_BIN="$FC" SERVE_VRAM_CMD="$FV" SERVE_SCOPE_MODE=direct UNSH_ARGV_LOG="$W/unsh-empty.log" \
  bash "$CANARY" --model "$M" --out "$W/ok-empty-unsh" >/dev/null
[ "$(grep -c -- '^-rn -- ' "$W/unsh-empty.log")" -eq 3 ]

# Default HF_ENDPOINT (unset in parent env) + warm-server baseline subtraction (MOCK_BASE_REQ=10, MOCK_BASE_GR=7)
install -d "$W/st-defhf"; LOG_DEF="$W/defhf.log"
def_out="$(env -u HF_ENDPOINT MOCK_STATE="$W/st-defhf" MOCK_ARGV_LOG="$LOG_DEF" MOCK_BASE_REQ=10 MOCK_BASE_GR=7 APR_BIN="$FA" SERVE_CURL_BIN="$FC" SERVE_VRAM_CMD="$FV" SERVE_SCOPE_MODE=direct HUB_UNSHARE_MODE=direct bash "$CANARY" --model "$M" --hf-ref "hf://org/custom:Q4@deadbee" --out "$W/ok-defhf")"
[ "$def_out" = "SERVE-HUB CANARY PASS delta_req=3 delta_graph=12 vram=10000->10250MB" ] || { echo "bad warm/defhf stdout '$def_out'" >&2; exit 1; }
if ! grep -Fq "HF=http://127.0.0.1:18080 pull hf://org/custom:Q4@deadbee" "$LOG_DEF"; then echo "MISSING_DEFAULT_HF_PULL" >&2; exit 1; fi
PATH="$W/bin:$PATH" bash "$CANARY" --self-test
[ "$(cat "$W/cargo.log")" = "test -p apr-cli --test nightly_serve_and_hub_canary_tests -- --nocapture" ]
echo "SERVE-HUB FULL PASS"
"#,
        "SERVE-HUB FULL PASS",
    );
}

#[test]
fn nightly_serve_and_hub_canary_workflow_wiring() {
    let wf = std::fs::read_to_string(repo_root().join(".github/workflows/nightly-gpu.yml"))
        .expect("read nightly-gpu.yml");
    let header = wf.split("\njobs:\n").next().expect("jobs section");
    assert!(
        header
            .lines()
            .any(|l| l.trim() == "- cron: \"0 21 * * *\"" || l.trim() == "- cron: '0 21 * * *'"),
        "missing uncommented 0 21 * * * cron"
    );
    assert!(
        header.lines().any(|l| l == "          - serve-hub-canary"),
        "missing uncommented serve-hub-canary lane option"
    );
    let job = wf
        .split("\n  serve-hub-canary:\n")
        .nth(1)
        .expect("serve-hub-canary job block");
    let want_job = concat!(
        "    name: serve-hub-canary (F-UMD-06 resident serve + offline Hub)\n",
        "    if: (github.event_name == 'schedule' && github.event.schedule == '0 21 * * *') || (github.event_name == 'workflow_dispatch' && inputs.lane == 'serve-hub-canary')\n",
        "    concurrency:\n",
        "      group: perf-yoga\n",
        "      cancel-in-progress: false\n",
        "    runs-on: [self-hosted, gpu, yoga, Linux, X64, cuda, ada]\n",
        "    timeout-minutes: 45\n",
        "    permissions:\n",
        "      contents: read\n",
        "    steps:\n",
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1\n",
        "        with:\n",
        "          fetch-depth: 1\n",
        "      - name: Run serve + Hub canary self-test and live check\n",
        "        env:\n",
        "          CANARY_MODEL_PATH: ${{ vars.APR_DECODE_GGUF }}\n",
        "        run: |\n",
        "          set -euo pipefail\n",
        "          bash scripts/nightly_serve_and_hub_canary.sh --self-test\n",
        "          [ -n \"$CANARY_MODEL_PATH\" ] && [ -f \"$CANARY_MODEL_PATH\" ] || { echo \"::error::missing provisioned model: $CANARY_MODEL_PATH\"; exit 1; }\n",
        "          cargo build --release -p apr-cli --bin apr --features cuda\n",
        "          APR_BIN=\"${GITHUB_WORKSPACE}/target/release/apr\"\n",
        "          [ -x \"$APR_BIN\" ] || { echo \"::error::missing apr binary: $APR_BIN\"; exit 1; }\n",
        "          flock -E 175 -w 600 /run/lock/fleet-gpu/gpu.lock env APR_BIN=\"$APR_BIN\" bash scripts/nightly_serve_and_hub_canary.sh --model \"$CANARY_MODEL_PATH\" --out \"${RUNNER_TEMP:-/var/tmp}/serve-hub-out\"",
    );
    assert_eq!(
        job.trim_end(),
        want_job,
        "serve-hub-canary job block drifted from exact pinned contract"
    );
}

#[test]
fn setup_and_script_skip_install_d_when_dir_exists() {
    struct TempGuard(PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let base_tmp = std::env::temp_dir();
    let pid = std::process::id();
    let stub_dir = TempGuard(base_tmp.join(format!("serve-canary-stub-install-{pid}")));
    let _ = std::fs::remove_dir_all(&stub_dir.0);
    std::fs::create_dir_all(&stub_dir.0).expect("create stub dir");
    let stub_install = stub_dir.0.join("install");
    let stub_systemd = stub_dir.0.join("systemd-run");
    let systemd_sentinel = stub_dir.0.join("systemd-run.called");
    std::fs::write(
        &stub_install,
        "#!/usr/bin/env bash\necho 'install must not run on existing dir' >&2\nexit 99\n",
    )
    .expect("write stub install");
    std::fs::write(
        &stub_systemd,
        "#!/usr/bin/env bash\nprintf 'called\\n' > \"$SYSTEMD_SENTINEL\"\necho 'systemd-run must not run in test' >&2\nexit 98\n",
    )
    .expect("write stub systemd-run");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub_install, std::fs::Permissions::from_mode(0o755))
            .expect("chmod stub install");
        std::fs::set_permissions(&stub_systemd, std::fs::Permissions::from_mode(0o755))
            .expect("chmod stub systemd-run");
    }
    let path_env = format!(
        "{}:{}",
        stub_dir.0.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    // 1. Existing TMPDIR: SETUP must skip `install -d` (non-root container safe).
    let existing_out = Command::new("bash")
        .arg("-c")
        .arg(format!("{SETUP}\necho SKIPPED_INSTALL_OK"))
        .env("TMPDIR", &base_tmp)
        .env("PATH", &path_env)
        .output()
        .expect("spawn bash with stub install");
    assert!(
        existing_out.status.success()
            && String::from_utf8_lossy(&existing_out.stdout).contains("SKIPPED_INSTALL_OK"),
        "SETUP must skip install -d when $WR already exists: rc={:?} stderr={}",
        existing_out.status.code(),
        String::from_utf8_lossy(&existing_out.stderr)
    );

    // 2. Script itself must skip `install -d` when OUT_DIR and TMPDIR already exist,
    //    never invoke systemd-run, and progress past `mktemp -d` to `SERVE_READY_TIMEOUT`.
    let existing_out_dir = TempGuard(base_tmp.join(format!("serve-canary-existing-out-{pid}")));
    let _ = std::fs::remove_dir_all(&existing_out_dir.0);
    std::fs::create_dir_all(&existing_out_dir.0).expect("create existing out dir");
    let canary = repo_root().join("scripts/nightly_serve_and_hub_canary.sh");
    let script_out = Command::new("bash")
        .arg(&canary)
        .arg("--model")
        .arg("/nonexistent-model.gguf")
        .arg("--out")
        .arg(&existing_out_dir.0)
        .env_remove("HF_ENDPOINT")
        .env_remove("HUB_UNSHARE_MODE")
        .env("TMPDIR", &base_tmp)
        .env("APR_BIN", "/bin/false")
        .env("SERVE_SCOPE_MODE", "direct")
        .env("SERVE_SYSTEMD_RUN_BIN", &stub_systemd)
        .env("SYSTEMD_SENTINEL", &systemd_sentinel)
        .env("SERVE_READY_POLLS", "1")
        .env("PATH", &path_env)
        .output()
        .expect("spawn canary script with stub install");
    let script_err = String::from_utf8_lossy(&script_out.stderr);
    let script_stdout = String::from_utf8_lossy(&script_out.stdout);
    assert!(
        script_out.status.code() != Some(99)
            && !systemd_sentinel.exists()
            && !script_err.contains("install must not run on existing dir")
            && (script_err.contains("SERVE_READY_TIMEOUT")
                || script_stdout.contains("SERVE_READY_TIMEOUT")),
        "script must skip install -d and systemd-run and reach SERVE_READY_TIMEOUT: sentinel={} rc={:?} stdout={script_stdout} stderr={script_err}",
        systemd_sentinel.exists(),
        script_out.status.code()
    );

    // 2a. Positive control for systemd-run sentinel: SERVE_SCOPE_MODE=systemd MUST trip the sentinel.
    let sys_ctrl = Command::new("bash")
        .arg(&canary)
        .arg("--model")
        .arg("/nonexistent-model.gguf")
        .arg("--out")
        .arg(&existing_out_dir.0)
        .env_remove("HF_ENDPOINT")
        .env_remove("HUB_UNSHARE_MODE")
        .env("TMPDIR", &base_tmp)
        .env("APR_BIN", "/bin/false")
        .env("SERVE_SCOPE_MODE", "systemd")
        .env("SERVE_SYSTEMD_RUN_BIN", &stub_systemd)
        .env("SYSTEMD_SENTINEL", &systemd_sentinel)
        .env("SERVE_READY_POLLS", "5")
        .env("PATH", &path_env)
        .output()
        .expect("spawn systemd positive control");
    assert!(
        systemd_sentinel.exists(),
        "positive control must observe systemd-run invocation via sentinel: rc={:?} stderr={}",
        sys_ctrl.status.code(),
        String::from_utf8_lossy(&sys_ctrl.stderr)
    );
    let _ = std::fs::remove_file(&systemd_sentinel);

    // 2d. Existing OUT_DIR owned by another user (e.g. /var/tmp when non-root) must be refused (-O).
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(meta) = std::fs::metadata("/var/tmp") {
            let my_uid = std::fs::metadata(&existing_out_dir.0)
                .map(|m| m.uid())
                .unwrap_or(0);
            if meta.uid() != my_uid {
                let foreign_out = Command::new("bash")
                    .arg(&canary)
                    .arg("--model")
                    .arg("/nonexistent-model.gguf")
                    .arg("--out")
                    .arg("/var/tmp")
                    .env_remove("HF_ENDPOINT")
                    .env_remove("HUB_UNSHARE_MODE")
                    .env("TMPDIR", &base_tmp)
                    .env("APR_BIN", "/bin/false")
                    .env("SERVE_SCOPE_MODE", "direct")
                    .env("SERVE_SYSTEMD_RUN_BIN", &stub_systemd)
                    .env("SYSTEMD_SENTINEL", &systemd_sentinel)
                    .env("SERVE_READY_POLLS", "1")
                    .env("PATH", &path_env)
                    .output()
                    .expect("spawn foreign OUT_DIR check");
                let foreign_err = String::from_utf8_lossy(&foreign_out.stderr);
                assert!(
                    !foreign_out.status.success()
                        && foreign_err.contains("OUT_DIR_NOT_OWNED")
                        && !systemd_sentinel.exists(),
                    "foreign-owned OUT_DIR must fail with OUT_DIR_NOT_OWNED: rc={:?} stderr={foreign_err}",
                    foreign_out.status.code()
                );

                // Also verify nightly_verb_canary.sh rejects foreign-owned OUT_DIR before clear_receipt (exit 3).
                let verb_canary = repo_root().join("scripts/nightly_verb_canary.sh");
                let dummy_model = stub_dir.0.join("dummy.gguf");
                std::fs::write(&dummy_model, b"dummy").expect("write dummy model");
                let verb_foreign = Command::new("bash")
                    .arg(&verb_canary)
                    .arg("--host")
                    .arg("jetson")
                    .arg("--model")
                    .arg(&dummy_model)
                    .arg("--out")
                    .arg("/var/tmp")
                    .env("CANARY_ALLOW_TEST_HOOKS", "1")
                    .env("CANARY_SYSTEMD_RUN_BIN", &stub_systemd)
                    .env("SYSTEMD_SENTINEL", &systemd_sentinel)
                    .env("TMPDIR", &base_tmp)
                    .output()
                    .expect("spawn verb canary foreign OUT_DIR check");
                let verb_err = String::from_utf8_lossy(&verb_foreign.stderr);
                assert!(
                    verb_foreign.status.code() == Some(3)
                        && verb_err.contains("FAIL [jetson] OUT_DIR_NOT_OWNED: /var/tmp")
                        && !systemd_sentinel.exists(),
                    "verb canary must reject foreign-owned OUT_DIR with exit 3 before clear_receipt or systemd-run: sentinel={} rc={:?} stderr={verb_err}",
                    systemd_sentinel.exists(),
                    verb_foreign.status.code()
                );
            }
        }
    }

    // 2b. Positive control: nonexistent OUT_DIR DOES trigger stub `install` (exit 99),
    //     proving PATH interception is active.
    let missing_out_dir = TempGuard(base_tmp.join(format!("serve-canary-missing-out-{pid}")));
    let _ = std::fs::remove_dir_all(&missing_out_dir.0);
    let ctrl_out = Command::new("bash")
        .arg(&canary)
        .arg("--model")
        .arg("/nonexistent-model.gguf")
        .arg("--out")
        .arg(&missing_out_dir.0)
        .env_remove("HF_ENDPOINT")
        .env_remove("HUB_UNSHARE_MODE")
        .env("TMPDIR", &base_tmp)
        .env("APR_BIN", "/bin/false")
        .env("SERVE_SCOPE_MODE", "direct")
        .env("SERVE_SYSTEMD_RUN_BIN", &stub_systemd)
        .env("SYSTEMD_SENTINEL", &systemd_sentinel)
        .env("SERVE_READY_POLLS", "1")
        .env("PATH", &path_env)
        .output()
        .expect("spawn positive control");
    let ctrl_err = String::from_utf8_lossy(&ctrl_out.stderr);
    assert!(
        ctrl_out.status.code() == Some(99)
            && ctrl_err.contains("install must not run on existing dir"),
        "positive control must invoke stub install on missing OUT_DIR: rc={:?} stderr={ctrl_err}",
        ctrl_out.status.code()
    );

    // 2c. Missing TMPDIR at the script itself (with existing OUT_DIR): must invoke `install -d`
    //     for RUN_ROOT (and create nested missing TMPDIR with real install).
    let missing_script_tmp = TempGuard(base_tmp.join(format!("serve-canary-missing-tmp-{pid}")));
    let _ = std::fs::remove_dir_all(&missing_script_tmp.0);
    let nested_script_tmp = missing_script_tmp.0.join("nested");
    let tmp_ctrl = Command::new("bash")
        .arg(&canary)
        .arg("--model")
        .arg("/nonexistent-model.gguf")
        .arg("--out")
        .arg(&existing_out_dir.0)
        .env_remove("HF_ENDPOINT")
        .env_remove("HUB_UNSHARE_MODE")
        .env("TMPDIR", &nested_script_tmp)
        .env("APR_BIN", "/bin/false")
        .env("SERVE_SCOPE_MODE", "direct")
        .env("SERVE_SYSTEMD_RUN_BIN", &stub_systemd)
        .env("SYSTEMD_SENTINEL", &systemd_sentinel)
        .env("SERVE_READY_POLLS", "1")
        .output()
        .expect("spawn script with missing TMPDIR");
    let tmp_err = String::from_utf8_lossy(&tmp_ctrl.stderr);
    assert!(
        nested_script_tmp.is_dir() && tmp_err.contains("SERVE_READY_TIMEOUT"),
        "script must create missing TMPDIR via install -d and reach SERVE_READY_TIMEOUT: dir={} rc={:?} stderr={tmp_err}",
        nested_script_tmp.is_dir(),
        tmp_ctrl.status.code()
    );

    // 3. Nested nonexistent TMPDIR (<root>/a/b): created via `install -d`.
    let missing_root = TempGuard(base_tmp.join(format!("serve-canary-missing-wr-{pid}")));
    let _ = std::fs::remove_dir_all(&missing_root.0);
    let missing = missing_root.0.join("a").join("b");
    let out = Command::new("bash")
        .arg("-c")
        .arg(format!("{SETUP}\n[ -d \"$WR\" ] && echo CREATED_OK"))
        .env("TMPDIR", &missing)
        .output()
        .expect("spawn bash");
    let created = missing.is_dir();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && created && stdout.contains("CREATED_OK"),
        "SETUP must create nested nonexistent TMPDIR via install -d: stdout={stdout} stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 4. Regular-file TMPDIR fails inside `install -d` before `mktemp`.
    let file_wr = TempGuard(base_tmp.join(format!("serve-canary-file-wr-{pid}")));
    std::fs::write(&file_wr.0, b"not a dir").expect("create regular file");
    let file_out = Command::new("bash")
        .arg("-c")
        .arg(format!("{SETUP}\necho SHOULD_NOT_REACH"))
        .env("TMPDIR", &file_wr.0)
        .output()
        .expect("spawn bash");
    let file_err = String::from_utf8_lossy(&file_out.stderr);
    let file_stdout = String::from_utf8_lossy(&file_out.stdout);
    assert!(
        !file_out.status.success()
            && !file_stdout.contains("SHOULD_NOT_REACH")
            && file_err.contains("install")
            && !file_err.contains("mktemp"),
        "regular-file TMPDIR must fail inside install -d: stdout={file_stdout} stderr={file_err}"
    );
}
