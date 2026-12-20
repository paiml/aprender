use std::path::PathBuf;
use std::process::Command;

#[test]
fn nightly_verb_canary_18_traps_and_boundaries() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let canary = root.join("scripts/nightly_verb_canary.sh");
    assert!(canary.is_file(), "missing {}", canary.display());

    let script = r#"
set -euo pipefail
WR="${TMPDIR:-/mnt/nvme-raid0/tmp}"; install -d "$WR"
W="$(mktemp -d "$WR/canary-test-XXXXXX")"
cleanup() { [ -n "${W:-}" ] && [ "$W" != "/" ] && [ -d "$W" ] && { find "$W" -mindepth 1 -delete 2>/dev/null || true; rmdir "$W" 2>/dev/null || true; }; }
trap cleanup EXIT

FA="$W/apr.sh"
cat > "$FA" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  --version) echo "apr 1.0.0 (${FAKE_SHA:-abcdef1})"; exit 0 ;;
  surface) [ "${FAKE_EMPTY_SURFACE:-0}" = "1" ] && echo '[]' || echo '[{"name":"run","category":"ModelExecute"},{"name":"inspect","category":"ModelExecute"}]'; exit 0 ;;
  embed|rerank)
    [ "${FAKE_UNSUP_FLAG_IGNORED:-0}" = "1" ] && echo "Flag ignored" >&2
    [ "${FAKE_UNSUP_NO_MARKER:-0}" != "1" ] && echo "NOT_SUPPORTED" >&2
    exit "${FAKE_UNSUP_RC:-6}" ;;
  *)
    if [ "${2:-}" = "--gpu" ]; then exit "${FAKE_PROBE_RC:-14}"; fi
    [ -n "${FAKE_VERB_RC:-}" ] && exit "$FAKE_VERB_RC"
    [ "${FAKE_POLLUTE_STDOUT:-0}" = "1" ] && echo "=== APR Run ==="
    [ "${FAKE_FLAG_IGNORED:-0}" = "1" ] && echo "not yet implemented. Flag ignored." >&2
    echo "[apr] ok" >&2; echo "ok"; exit 0 ;;
esac
EOF
FSYS="$W/systemd-run.sh"
cat > "$FSYS" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${SYS_ARGV_LOG}"
while [ $# -gt 0 ]; do [ "$1" = "--" ] && { shift; break; }; shift; done
exec "$@"
EOF
chmod +x "$FA" "$FSYS"

OUT="$W/out"; PROBE="$W/qwen4exp.gguf"; : > "$PROBE"; TRAPS=0
BE=(env APR_BIN="$FA" CANARY_HEAD_SHA=abcdef1 CANARY_SCOPE_MODE=direct CANARY_DISK_FREE_PCT=50 CANARY_DISK_FREE_KB=1048576 CANARY_SCRATCH_ROOT="$W")

assert_fail_rc1() {
  local nm="$1" ex="$2" o="" rc=0; shift 2
  o="$("${BE[@]}" "$@" 2>&1)" || rc=$?
  if [ "$rc" -ne 1 ] || ! grep -q "$ex" <<<"$o"; then
    echo "HARNESS_BROKEN: trap '$nm' rc=$rc (want 1) expected='$ex' got='$o'" >&2; exit 1
  fi
  TRAPS=$((TRAPS + 1))
}

assert_fail_rc1 "0-verb" "VACUOUS_SURFACE" env FAKE_EMPTY_SURFACE=1 bash "$CANARY" --host jetson --out "$OUT"
printf 'oom_kill 1\n' > "$W/me"
assert_fail_rc1 "oom-cgroup" "OOM_KILLED" env CANARY_CGROUP_EVENTS="$W/me" bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "oom-rc137" "OOM_KILLED" env FAKE_VERB_RC=137 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "timeout-verb" "TIMEOUT" env FAKE_VERB_RC=124 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "verb-failed" "VERB_FAILED" env FAKE_VERB_RC=2 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "stdout-pollute" "STDOUT_POLLUTION" env FAKE_POLLUTE_STDOUT=1 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "flag-ignored" "FLAG_IGNORED" env FAKE_FLAG_IGNORED=1 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "wrong-probe-rc" "WRONG_EXIT_CODE" env FAKE_PROBE_RC=5 bash "$CANARY" --host jetson --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc1 "slow-refusal-100ms" "SLOW_REFUSAL" env CANARY_NOW_MS_CMD="if [ -f '$W/t100' ]; then echo 100; else : > '$W/t100'; echo 0; fi" bash "$CANARY" --host jetson --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc1 "stale-sha" "STALE_BINARY" env FAKE_SHA=deadbee bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "unsup-oom137" "OOM_KILLED" env FAKE_UNSUP_RC=137 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "unsup-timeout124" "TIMEOUT" env FAKE_UNSUP_RC=124 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "unsup-wrong-rc5" "WRONG_UNSUPPORTED_RC" env FAKE_UNSUP_RC=5 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "unsup-no-marker" "MISSING_NOT_SUPPORTED" env FAKE_UNSUP_NO_MARKER=1 bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "unsup-flag-ignored" "FLAG_IGNORED" env FAKE_UNSUP_FLAG_IGNORED=1 bash "$CANARY" --host jetson --out "$OUT"
TRACE="$W/trace"
assert_fail_rc1 "lowdisk-9pct" "LOW_DISK" env CANARY_DISK_FREE_PCT=9 CANARY_SCRATCH_TRACE="$TRACE" bash "$CANARY" --host jetson --out "$OUT"
SC="$(cat "$TRACE")"; if [ -z "$SC" ] || [ -d "$SC" ]; then echo "HARNESS_BROKEN: EXIT trap leaked '$SC'" >&2; exit 1; fi
assert_fail_rc1 "unreach-host" "UNREACHABLE_HOST" env CANARY_HOST_CHECK_CMD=false bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc1 "disk-delta-51mb" "DISK_DELTA_EXCEEDED" env CANARY_DISK_FREE_KB_CMD="if [ -f '$W/d51' ]; then echo 996352; else : > '$W/d51'; echo 1048576; fi" bash "$CANARY" --host jetson --out "$OUT"

"${BE[@]}" CANARY_DISK_FREE_PCT=10 \
  CANARY_DISK_FREE_KB_CMD="if [ -f '$W/d50' ]; then echo 997376; else : > '$W/d50'; echo 1048576; fi" \
  CANARY_NOW_MS_CMD="n=\$(cat '$W/t99' 2>/dev/null || echo 0); echo \$((n+1)) > '$W/t99'; echo \$(( (n % 2) * 99 ))" \
  bash "$CANARY" --host jetson --probe-35b "$PROBE" --out "$OUT" >/dev/null
if ! grep -q '"not_measured":0' "$OUT/canary-jetson.json"; then echo "HARNESS_BROKEN: expected not_measured:0" >&2; exit 1; fi
if ! sha256sum -c "$OUT/canary-jetson.json.sha256" >/dev/null; then echo "HARNESS_BROKEN: bad sha256" >&2; exit 1; fi

"${BE[@]}" bash "$CANARY" --host jetson --out "$W/out2" >/dev/null
if ! grep -q '"not_measured":2' "$W/out2/canary-jetson.json"; then echo "HARNESS_BROKEN: expected not_measured:2" >&2; exit 1; fi

install -d "$W/bin"
printf '#!/usr/bin/env bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted on"\necho "/dev/mock 2000000 1780000 220000 89%% /"\n' > "$W/bin/df"
chmod +x "$W/bin/df"
PATH="$W/bin:$PATH" env APR_BIN="$FA" CANARY_HEAD_SHA=abcdef1 CANARY_SCOPE_MODE=direct CANARY_SCRATCH_ROOT="$W" bash "$CANARY" --host jetson --out "$W/out-df" >/dev/null
if ! grep -q '"status":"PASS"' "$W/out-df/canary-jetson.json"; then echo "HARNESS_BROKEN: df fallback failed" >&2; exit 1; fi

for pair in "jetson:6G" "lambda-labs:20G" "gx10:96G"; do
  h="${pair%%:*}"; cap="${pair##*:}"; log="$W/sys-${h}.log"
  "${BE[@]}" CANARY_SCOPE_MODE=systemd CANARY_SYSTEMD_RUN_BIN="$FSYS" SYS_ARGV_LOG="$log" bash "$CANARY" --host "$h" --out "$W/out-${h}" >/dev/null
  if ! grep -q -- "--user --scope --collect -p MemoryMax=${cap} -p MemorySwapMax=0 -p RuntimeMaxSec=900 --" "$log"; then
    echo "HARNESS_BROKEN: bad systemd-run argv for $h: $(cat "$log")" >&2; exit 1
  fi
done
echo "SELF-TEST PASS (${TRAPS}/18 traps rejected, all boundaries + systemd-run + df verified)"
"#;

    let out = Command::new("bash")
        .arg("-c")
        .arg(script)
        .env("CANARY", &canary)
        .output()
        .expect("spawn bash");
    assert!(
        out.status.success(),
        "selftest failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("SELF-TEST PASS (18/18 traps rejected"),
        "{stdout}"
    );
}
