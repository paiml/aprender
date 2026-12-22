use std::path::PathBuf;
use std::process::Command;

const SETUP: &str = r#"
set -euo pipefail
WR="${TMPDIR:-/var/tmp}"; [ -d "$WR" ] || install -d "$WR"
W="$(mktemp -d "$WR/canary-test-XXXXXX")"
cleanup() { [ -n "${W:-}" ] && [ "$W" != "/" ] && [ -d "$W" ] && { find "$W" -mindepth 1 -delete 2>/dev/null || true; rmdir "$W" 2>/dev/null || true; }; }
trap cleanup EXIT
FA="$W/apr.sh"
cat > "$FA" <<'EOF'
#!/usr/bin/env bash
[ -n "${FAKE_ARGV_LOG:-}" ] && printf '%s\n' "$*" >> "$FAKE_ARGV_LOG"
case "${1:-}" in
  --version) [ "${FAKE_VER_FAIL:-0}" = "1" ] && exit 1; echo "apr 1.0.0 (${FAKE_SHA:-abcdef1})"; exit 0 ;;
  surface)
    [ "${FAKE_SURF_FAIL:-0}" = "1" ] && exit 1
    if [ -n "${FAKE_SURFACE_FILE:-}" ]; then cat "$FAKE_SURFACE_FILE"
    elif [ "${FAKE_EMPTY_SURFACE:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[]}\n'
    elif [ "${FAKE_BAD_SCHEMA:-0}" = "1" ]; then printf '{"schema":"other/v1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model","long":null},{"role":"backend","long":"gpu"}]}]}\n'
    elif [ "${FAKE_BAD_SCHEMA_PREFIX:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface-x/v1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model","long":null},{"role":"backend","long":"gpu"}]}]}\n'
    elif [ "${FAKE_BAD_JSON:-0}" = "1" ]; then printf '{not-json\n'
    elif [ "${FAKE_NO_RUN_VERB:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[{"path":["bench"],"key":"bench","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]}]}\n'
    elif [ "${FAKE_NO_GPU_VERBS:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["inspect"],"key":"inspect","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["validate"],"key":"validate","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["lint"],"key":"lint","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["bench"],"key":"bench","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["eval"],"key":"eval","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["qa"],"key":"qa","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["profile"],"key":"profile","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["check"],"key":"check","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]}]}\n'
    elif [ "${FAKE_MISSING_BENCH_11:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]},{"path":["inspect"],"key":"inspect","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["validate"],"key":"validate","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["lint"],"key":"lint","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["eval"],"key":"eval","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["qa"],"key":"qa","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["profile"],"key":"profile","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["check"],"key":"check","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["tensors"],"key":"tensors","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["tree"],"key":"tree","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["hex"],"key":"hex","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]}]}\n'
    elif [ -n "${FAKE_OMIT_VERB:-}" ]; then
      printf '{"schema":"apr-cli-surface/v1.1","commands":['; sep=""
      for k in run inspect validate lint bench eval qa profile check tensors tree hex; do
        [ "$k" = "$FAKE_OMIT_VERB" ] && continue
        printf '%s{"path":["%s"],"key":"%s","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]}' "$sep" "$k" "$k"; sep=","
      done; printf ']}\n'
    elif [ "${FAKE_ONE_GPU_VERB:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]},{"path":["inspect"],"key":"inspect","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["validate"],"key":"validate","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["lint"],"key":"lint","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["bench"],"key":"bench","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["eval"],"key":"eval","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["qa"],"key":"qa","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["profile"],"key":"profile","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["check"],"key":"check","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]}]}\n'
    elif [ "${FAKE_MISSING_BOOL_KEY:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[{"path":["run"],"key":"run","foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]}]}\n'
    elif [ "${FAKE_DUP_VERBS:-0}" = "1" ]; then printf '{"schema":"apr-cli-surface/v1.1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]},{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]}]}\n'
    elif [ "${FAKE_NON_MODEL_SURFACE:-0}" = "1" ]; then
      cat <<'JSON'
{
  "schema": "apr-cli-surface/v1.1",
  "commands": [
    {"path": ["serve", "run"], "key": "serve run", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}, {"long": "gpu"}]},
    {"path": ["chat"], "key": "chat", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}, {"long": "gpu"}]},
    {"path": ["code"], "key": "code", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}, {"long": "gpu"}]},
    {"path": ["hid"], "key": "hid", "hidden": true, "foreign": false, "leaf": true, "args": [{"role": "model"}, {"long": "gpu"}]},
    {"path": ["for"], "key": "for", "hidden": false, "foreign": true, "leaf": true, "args": [{"role": "model"}, {"long": "gpu"}]},
    {"path": ["grp"], "key": "grp", "hidden": false, "foreign": false, "leaf": false, "args": [{"role": "model"}, {"long": "gpu"}]},
    {"path": ["tui"], "key": "tui", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["showcase"], "key": "showcase", "hidden": false, "foreign": false, "leaf": true, "args": [{"long": "gpu"}]}
  ]
}
JSON
    elif [ "${FAKE_SINGLE_VERB:-0}" = "1" ]; then
      cat <<'JSON'
{
  "schema": "apr-cli-surface/v1.1",
  "commands": [
    {
      "args": [{"name": "model", "role": "model"}, {"name": "--gpu", "long": "gpu"}],
      "flags": [{"name": "--json"}],
      "path": ["run"],
      "key": "run",
      "hidden": false,
      "foreign": false,
      "leaf": true
    }
  ]
}
JSON
    else
      cat <<'JSON'
{
  "schema": "apr-cli-surface/v1.1",
  "commands": [
    {
      "args": [{"name": "model", "role": "model"}, {"name": "--gpu", "long": "gpu"}],
      "path": ["run"],
      "key": "run",
      "hidden": false,
      "foreign": false,
      "leaf": true
    },
    {
      "flags": [{"name": "--gpu"}, {"name": "--json"}],
      "path": ["bench"],
      "key": "bench",
      "hidden": false,
      "foreign": false,
      "leaf": true,
      "args": [{"role": "model"}, {"long": "gpu"}]
    },
    {"path": ["inspect"], "key": "inspect", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["validate"], "key": "validate", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["lint"], "key": "lint", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["eval"], "key": "eval", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["qa"], "key": "qa", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["profile"], "key": "profile", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]},
    {"path": ["check"], "key": "check", "hidden": false, "foreign": false, "leaf": true, "args": [{"role": "model"}]}
  ]
}
JSON
    fi
    exit 0 ;;
  embed|rerank)
    [ -n "${FAKE_UNSUP_OOM_FILE:-}" ] && printf 'oom_kill 1\n' > "$FAKE_UNSUP_OOM_FILE"
    [ "${FAKE_UNSUP_FLAG_IGNORED:-0}" = "1" ] && echo "Flag ignored" >&2
    [ "${FAKE_UNSUP_FLAG_IGNORED_STDOUT:-0}" = "1" ] && echo "Flag ignored"
    [ "${FAKE_UNSUP_PANIC:-0}" = "1" ] && echo "thread 'main' panicked at embed.rs:1" >&2
    if [ "${FAKE_UNSUP_NO_MARKER:-0}" != "1" ] && [ "${FAKE_FAIL_UNSUP:-}" != "$1" ]; then
      if [ "${FAKE_UNSUP_STDOUT_MARKER:-0}" = "1" ]; then echo "NOT_SUPPORTED"; else echo "NOT_SUPPORTED" >&2; fi
    fi
    if [ "${FAKE_FAIL_UNSUP:-}" = "$1" ]; then exit "${FAKE_FAIL_UNSUP_RC:-6}"; fi
    exit "${FAKE_UNSUP_RC:-6}" ;;
  *)
    [ "${FAKE_DRAIN_STDIN:-0}" = "1" ] && cat >/dev/null
    if [ "${2:-}" = "--gpu" ]; then [ -n "${FAKE_PROBE_SLEEP:-}" ] && sleep "$FAKE_PROBE_SLEEP"; [ "${FAKE_PROBE_PANIC:-0}" = "1" ] && echo "thread 'main' panicked at probe.rs:1" >&2; if [ "${FAKE_PROBE_BAD_MSG:-0}" = "1" ]; then echo "error: model file not found" >&2; else echo "GPU_OOM: model exceeds VRAM budget" >&2; fi; exit "${FAKE_PROBE_RC:-14}"; fi
    [ -n "${FAKE_VERB_RC:-}" ] && exit "$FAKE_VERB_RC"
    [ "${FAKE_POLLUTE_STDOUT:-0}" = "1" ] && echo "=== APR Run ==="
    [ "${FAKE_POLLUTE_STDERR:-0}" = "1" ] && echo "=== APR Run ===" >&2
    [ "${FAKE_FLAG_IGNORED:-0}" = "1" ] && echo "not yet implemented. Flag ignored." >&2
    [ "${FAKE_FLAG_IGNORED_STDOUT:-0}" = "1" ] && echo "Flag ignored"
    [ "${FAKE_PANIC_OUT:-0}" = "1" ] && echo "thread 'main' panicked at src/main.rs:1" >&2
    [ "${FAKE_ERROR_OUT:-0}" = "1" ] && echo "error: model failed silently" >&2
    [ "${FAKE_LOAD_FAILED_OUT:-0}" = "1" ] && echo "Model load failed"
    [ "${FAKE_EMPTY_STDOUT:-0}" = "1" ] && exit 0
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
OUT="$W/out"; PROBE="$W/qwen4exp.gguf"; M="$W/m.gguf"; : > "$PROBE"; : > "$M"; TRAPS=0
BE=(env CANARY_ALLOW_TEST_HOOKS=1 APR_BIN="$FA" CANARY_HEAD_SHA=abcdef1 CANARY_SCOPE_MODE=direct CANARY_DISK_FREE_PCT=50 CANARY_DISK_FREE_KB=1048576 CANARY_SCRATCH_ROOT="$W")
assert_fail_rc() {
  local want_rc="$1" nm="$2" ex="$3" o="" rc=0; shift 3
  o="$("${BE[@]}" "$@" 2>&1)" || rc=$?
  if [ "$rc" -ne "$want_rc" ] || ! grep -Fq "$ex" <<<"$o"; then
    echo "HARNESS_BROKEN: trap '$nm' rc=$rc (want $want_rc) expected='$ex' got='$o'" >&2; exit 1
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
    run_case_inner(body, expect_stdout, false);
}

fn canary_base_command(canary: &std::path::Path, full: &str) -> Command {
    let mut cmd = Command::new("bash");
    cmd.arg("-c")
        .arg(full)
        .env("CANARY", canary)
        .env("TMPDIR", "/tmp");
    cmd
}

fn run_case_inner(body: &str, expect_stdout: &str, drop_root: bool) {
    let canary = repo_root().join("scripts/nightly_verb_canary.sh");
    assert!(canary.is_file(), "missing {}", canary.display());
    let full = format!("{SETUP}\n{body}");
    let mut cmd = canary_base_command(&canary, &full);
    #[cfg(unix)]
    if drop_root {
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::process::CommandExt;
        if std::fs::metadata("/proc/self").ok().map(|m| m.uid()) == Some(0) {
            cmd.uid(65534).gid(65534);
        }
    }
    let out = cmd.output().expect("spawn bash");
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
fn nightly_verb_canary_usage_and_failure_traps() {
    run_case(
        r#"
assert_fail_rc 2 "usage-bogus" "ERROR: unknown arg: --bogus" bash "$CANARY" --bogus
assert_fail_rc 2 "usage-host" "ERROR: --host must be jetson|gpu-ada|lambda-labs|gx10 (got 'nope')" bash "$CANARY" --host nope
assert_fail_rc 2 "usage-host-missing" "ERROR: missing value for --host" bash "$CANARY" --host
assert_fail_rc 2 "usage-out-missing" "ERROR: missing value for --out" bash "$CANARY" --host jetson --out
assert_fail_rc 2 "usage-out-dotdot" "ERROR: invalid --out path" bash "$CANARY" --host jetson --out ../x
assert_fail_rc 2 "usage-out-empty" "ERROR: invalid --out path" bash "$CANARY" --host jetson --out ""
assert_fail_rc 2 "missing-model" "ERROR: --model file is required" bash "$CANARY" --host jetson --out "$OUT"
assert_fail_rc 2 "nonexistent-model" "ERROR: --model file is required" bash "$CANARY" --host jetson --model /nonexistent/m.gguf --out "$OUT"
assert_fail_rc 2 "usage-scratch" "ERROR: invalid scratch root" env CANARY_SCRATCH_ROOT=.. bash "$CANARY" --host jetson --model "$M" --out "$OUT"
assert_fail_rc 2 "min-verbs-zero" "ERROR: --min-verbs must be >= 1" bash "$CANARY" --host jetson --model "$M" --min-verbs 0 --out "$OUT"
assert_fail_rc 2 "min-verbs-00" "ERROR: --min-verbs must be >= 1" bash "$CANARY" --host jetson --model "$M" --min-verbs 00 --out "$OUT"
assert_fail_rc 2 "min-verbs-000" "ERROR: --min-verbs must be >= 1" bash "$CANARY" --host jetson --model "$M" --min-verbs 000 --out "$OUT"
assert_fail_rc 2 "min-verbs-01" "ERROR: --min-verbs must be >= 1" bash "$CANARY" --host jetson --model "$M" --min-verbs 01 --out "$OUT"
assert_fail_rc 2 "min-verbs-nan" "ERROR: --min-verbs must be >= 1" bash "$CANARY" --host jetson --model "$M" --min-verbs abc --out "$OUT"
assert_fail_rc 1 "missing-apr-bin" "MISSING_APR_BIN: '/nonexistent/apr'" env APR_BIN=/nonexistent/apr bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
: > "$W/nonexec-apr"
assert_fail_rc 1 "nonexec-apr-bin" "MISSING_APR_BIN: '$W/nonexec-apr'" env APR_BIN="$W/nonexec-apr" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "min-verbs-2-on-1" "VACUOUS_SURFACE: verbs=1 < min=2" env FAKE_SINGLE_VERB=1 bash "$CANARY" --host jetson --min-verbs 2 --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "0-verb" "VACUOUS_SURFACE" env FAKE_EMPTY_SURFACE=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "surf-fail" "VACUOUS_SURFACE" env FAKE_SURF_FAIL=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "bad-schema" "VACUOUS_SURFACE" env FAKE_BAD_SCHEMA=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "bad-schema-prefix" "VACUOUS_SURFACE" env FAKE_BAD_SCHEMA_PREFIX=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "bad-json" "VACUOUS_SURFACE" env FAKE_BAD_JSON=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "non-model-cat" "VACUOUS_SURFACE" env FAKE_NON_MODEL_SURFACE=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "missing-required-run" "MISSING_REQUIRED_VERB: run" env FAKE_NO_RUN_VERB=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "no-gpu-verbs" "NO_GPU_VERBS" env FAKE_NO_GPU_VERBS=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "missing-bool-key" "VACUOUS_SURFACE" env FAKE_MISSING_BOOL_KEY=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "missing-bench-11v" "MISSING_REQUIRED_VERB: bench" env FAKE_MISSING_BENCH_11=1 bash "$CANARY" --host jetson --min-verbs 10 --model "$M" --probe-35b "$PROBE" --out "$OUT"
for omit_v in run inspect validate lint bench eval qa profile check; do
  assert_fail_rc 1 "missing-core-$omit_v" "MISSING_REQUIRED_VERB: $omit_v" env FAKE_OMIT_VERB="$omit_v" bash "$CANARY" --host jetson --min-verbs 10 --model "$M" --probe-35b "$PROBE" --out "$OUT"
done
assert_fail_rc 1 "dup-verbs-min2" "VACUOUS_SURFACE: verbs=1 < min=2" env FAKE_DUP_VERBS=1 bash "$CANARY" --host jetson --min-verbs 2 --model "$M" --probe-35b "$PROBE" --out "$OUT"
printf 'oom_kill 1\n' > "$W/me"
assert_fail_rc 1 "oom-cgroup" "OOM_KILLED" env CANARY_CGROUP_EVENTS="$W/me" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "oom-rc137" "OOM_KILLED" env FAKE_VERB_RC=137 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "timeout-verb" "TIMEOUT" env FAKE_VERB_RC=124 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "verb-failed-rc2" "VERB_FAILED: verb=bench rc=2" env FAKE_VERB_RC=2 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "verb-failed-rc1" "VERB_FAILED: verb=bench rc=1" env FAKE_VERB_RC=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "stdout-pollute" "STDOUT_POLLUTION" env FAKE_POLLUTE_STDOUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "stderr-pollute" "STDOUT_POLLUTION" env FAKE_POLLUTE_STDERR=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "flag-ignored" "FLAG_IGNORED" env FAKE_FLAG_IGNORED=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "flag-ignored-stdout" "FLAG_IGNORED" env FAKE_FLAG_IGNORED_STDOUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "panic-on-exit0" "ERROR_OR_PANIC_OUTPUT: verb=bench" env FAKE_PANIC_OUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "error-on-exit0" "ERROR_OR_PANIC_OUTPUT: verb=bench" env FAKE_ERROR_OUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "model-load-failed-exit0" "ERROR_OR_PANIC_OUTPUT: verb=bench" env FAKE_LOAD_FAILED_OUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "empty-stdout-exit0" "EMPTY_STDOUT: verb=bench" env FAKE_EMPTY_STDOUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "probe-panic" "PROBE_PANIC: verb=bench" env FAKE_PROBE_PANIC=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "probe-bad-msg" "MISSING_REFUSAL_MARKER: verb=bench" env FAKE_PROBE_BAD_MSG=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "unsup-panic" "ERROR_OR_PANIC_OUTPUT: verb=embed" env FAKE_UNSUP_PANIC=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "probe-rc5" "WRONG_EXIT_CODE: verb=bench probe_rc=5 expected=14" env FAKE_PROBE_RC=5 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "probe-rc137" "WRONG_EXIT_CODE: verb=bench probe_rc=137 expected=14" env FAKE_PROBE_RC=137 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "slow-refusal-100ms" "SLOW_REFUSAL" env CANARY_NOW_MS_CMD="if [ -f '$W/t100' ]; then echo 100; else : > '$W/t100'; echo 0; fi" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "slow-refusal-uptime" "SLOW_REFUSAL" env -u CANARY_NOW_MS_CMD FAKE_PROBE_SLEEP=0.2 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "stale-sha" "STALE_BINARY" env FAKE_SHA=deadbee bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "ver-fail" "STALE_BINARY" env FAKE_VER_FAIL=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "unsup-oom137" "OOM_KILLED: verb=embed rc=137" env FAKE_UNSUP_RC=137 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "unsup-oom-cg" "OOM_KILLED: verb=embed" env CANARY_CGROUP_EVENTS="$W/me-unsup" FAKE_UNSUP_OOM_FILE="$W/me-unsup" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "unsup-timeout124" "TIMEOUT: verb=embed rc=124" env FAKE_UNSUP_RC=124 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "embed-wrong-rc5" "WRONG_UNSUPPORTED_RC: embed rc=5 expected=6" env FAKE_FAIL_UNSUP=embed FAKE_FAIL_UNSUP_RC=5 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "rerank-wrong-rc5" "WRONG_UNSUPPORTED_RC: rerank rc=5 expected=6" env FAKE_FAIL_UNSUP=rerank FAKE_FAIL_UNSUP_RC=5 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "embed-no-marker" "MISSING_NOT_SUPPORTED: embed" env FAKE_UNSUP_NO_MARKER=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "rerank-no-marker" "MISSING_NOT_SUPPORTED: rerank" env FAKE_FAIL_UNSUP=rerank bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "unsup-flag-ignored" "FLAG_IGNORED" env FAKE_UNSUP_FLAG_IGNORED=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "unsup-flag-ignored-stdout" "FLAG_IGNORED" env FAKE_UNSUP_FLAG_IGNORED_STDOUT=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
TRACE="$W/trace"
assert_fail_rc 1 "lowdisk-9pct" "LOW_DISK" env CANARY_DISK_FREE_PCT=9 CANARY_SCRATCH_TRACE="$TRACE" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
SC="$(cat "$TRACE")"; if [ -z "$SC" ] || [ -d "$SC" ]; then echo "HARNESS_BROKEN: leaked '$SC'" >&2; exit 1; fi
assert_fail_rc 1 "unreach-host" "UNREACHABLE_HOST" env CANARY_HOST_CHECK_CMD=false bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "disk-delta-51mb" "DISK_DELTA_EXCEEDED" env CANARY_DISK_FREE_KB_CMD="if [ -f '$W/d51' ]; then echo 996352; else : > '$W/d51'; echo 1048576; fi" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"
assert_fail_rc 1 "vacuous-unmeasured-2v" "VACUOUS_UNMEASURED: not_measured=2 > 0" bash "$CANARY" --host jetson --model "$M" --out "$OUT"
assert_fail_rc 1 "vacuous-unmeasured-1v" "VACUOUS_UNMEASURED: not_measured=1 > 0" env FAKE_ONE_GPU_VERB=1 bash "$CANARY" --host jetson --model "$M" --out "$OUT"
echo "TRAPS PASS (${TRAPS}/73)"
"#,
        "TRAPS PASS (73/73)",
    );
}

#[test]
fn nightly_verb_canary_positive_boundaries_and_exact_receipt() {
    run_case(
        r#"
LOG2="$W/v2.log"
PASS_OUT="$("${BE[@]}" FAKE_ARGV_LOG="$LOG2" CANARY_DISK_FREE_PCT=10 \
  CANARY_DISK_FREE_KB_CMD="if [ -f '$W/d50' ]; then echo 997376; else : > '$W/d50'; echo 1048576; fi" \
  CANARY_NOW_MS_CMD="n=\$(cat '$W/t99' 2>/dev/null || echo 0); echo \$((n+1)) > '$W/t99'; echo \$(( (n % 2) * 99 ))" \
  bash "$CANARY" --host jetson --min-verbs 9 --model "$M" --probe-35b "$PROBE" --out "$OUT")"
[ "$PASS_OUT" = "CANARY PASS [jetson] verbs_run=9 not_measured=0 sha=abcdef1" ] || { echo "bad stdout '$PASS_OUT'" >&2; exit 1; }
for want_v in "surface --json" "run $M" "bench $M" "run --gpu $PROBE" "bench --gpu $PROBE"; do grep -Fqx -- "$want_v" "$LOG2" || { echo "missing argv '$want_v'" >&2; exit 1; }; done
for bad_v in "model" "--gpu" "--json"; do ! grep -Fqx -- "$bad_v" "$LOG2" || { echo "nested key leaked: $bad_v" >&2; exit 1; }; done
WANT_JSON='{"host":"jetson","binary_build_sha":"abcdef1","git_head_sha":"abcdef1","verbs_run":9,"not_measured":0,"oom_kill":0,"disk_delta_mb":50,"status":"PASS"}'
[ "$(cat "$OUT/canary-jetson.json")" = "$WANT_JSON" ] || { echo "receipt mismatch" >&2; exit 1; }
sha256sum -c "$OUT/canary-jetson.json.sha256" >/dev/null
"${BE[@]}" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT" >/dev/null
[ "$(wc -l < "$OUT/canary-jetson.json")" -eq 1 ] || { echo "receipt appended instead of overwritten" >&2; exit 1; }
[ "$(wc -l < "$OUT/canary-jetson.json.sha256")" -eq 1 ] || { echo "sha256 appended instead of overwritten" >&2; exit 1; }
sha256sum -c "$OUT/canary-jetson.json.sha256" >/dev/null
LOG_STDIN="$W/v-stdin.log"
STDIN_OUT="$("${BE[@]}" FAKE_ARGV_LOG="$LOG_STDIN" FAKE_DRAIN_STDIN=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-stdin")"
[ "$STDIN_OUT" = "CANARY PASS [jetson] verbs_run=9 not_measured=0 sha=abcdef1" ] || { echo "stdin-drain ate verbs: '$STDIN_OUT'" >&2; exit 1; }
for want_v in "run $M" "bench $M"; do grep -Fqx -- "$want_v" "$LOG_STDIN" || { echo "stdin-drain dropped verb $want_v" >&2; exit 1; }; done
LOG_SYS_STDIN="$W/v-sys-stdin.log"; SYS_STDIN_LOG="$W/sys-stdin.log"
SYS_STDIN_OUT="$("${BE[@]}" CANARY_SCOPE_MODE=systemd CANARY_SYSTEMD_RUN_BIN="$FSYS" SYS_ARGV_LOG="$SYS_STDIN_LOG" FAKE_ARGV_LOG="$LOG_SYS_STDIN" FAKE_DRAIN_STDIN=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-sys-stdin")"
[ "$SYS_STDIN_OUT" = "CANARY PASS [jetson] verbs_run=9 not_measured=0 sha=abcdef1" ] || { echo "systemd stdin-drain ate verbs: '$SYS_STDIN_OUT'" >&2; exit 1; }
for want_v in "run $M" "bench $M"; do grep -Fqx -- "$want_v" "$LOG_SYS_STDIN" || { echo "systemd stdin-drain dropped verb $want_v" >&2; exit 1; }; done
sed 's| </dev/null||g' "$CANARY" > "$W/canary-nostdin.sh"
assert_fail_rc 1 "vacuous-sweep-nostdin" "FAIL [jetson] VACUOUS_SWEEP: verbs_run=1 < min=9" env FAKE_DRAIN_STDIN=1 bash "$W/canary-nostdin.sh" --host jetson --min-verbs 9 --model "$M" --probe-35b "$PROBE" --out "$W/out-nostdin"
echo "BOUNDARIES PASS"
"#,
        "BOUNDARIES PASS",
    );
}

#[test]
fn nightly_verb_canary_clears_stale_receipt_on_every_exit() {
    run_case_inner(
        r#"
seed_pass() { "${BE[@]}" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$1" >/dev/null; }
assert_gone() { if [ -e "$1/canary-jetson.json" ] || [ -e "$1/canary-jetson.json.sha256" ]; then echo "stale PASS receipt survived $2" >&2; exit 1; fi; }
seed_pass "$OUT"; assert_fail_rc 1 "fail-clears-stale-receipt" "VERB_FAILED: verb=bench rc=1" env FAKE_VERB_RC=1 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"; assert_gone "$OUT" "FAIL"
seed_pass "$OUT"; assert_fail_rc 1 "stale-bin-clears-receipt" "STALE_BINARY" env FAKE_SHA=deadbee bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT"; assert_gone "$OUT" "STALE_BINARY"
seed_pass "$OUT"; : > "$W/not-a-dir"; bad_rc=0; "${BE[@]}" CANARY_SCRATCH_ROOT="$W/not-a-dir" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$OUT" >/dev/null 2>&1 || bad_rc=$?; [ "$bad_rc" -ne 0 ]; assert_gone "$OUT" "install -d"
seed_pass "$OUT"; assert_fail_rc 2 "bogus-clears-receipt" "ERROR: unknown arg: --bogus" bash "$CANARY" --host jetson --out "$OUT" --bogus; assert_gone "$OUT" "--bogus"
seed_pass "$OUT"; assert_fail_rc 2 "bad-out-dotdot-refuses" "ERROR: invalid --out path" bash "$CANARY" --host jetson --out "$OUT/../out"
[ -f "$OUT/canary-jetson.json" ] || { echo "invalid --out .. path should not be unlinked" >&2; exit 1; }
seed_pass "$OUT"; assert_fail_rc 2 "bad-scratch-clears-receipt" "ERROR: invalid scratch root" env CANARY_SCRATCH_ROOT="$W/x/../y" bash "$CANARY" --host jetson --model "$M" --out "$OUT"; assert_gone "$OUT" "invalid scratch"
install -d "$W/t-trail"; "${BE[@]}" TMPDIR="$W/t-trail" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" >/dev/null
assert_fail_rc 2 "trailing-out-clears-receipt" "ERROR: missing value for --out" env TMPDIR="$W/t-trail" bash "$CANARY" --host jetson --out
assert_gone "$W/t-trail/canary-out" "trailing --out"
seed_pass "$OUT"; assert_fail_rc 2 "bogus-before-host" "ERROR: unknown arg: --bogus" bash "$CANARY" --bogus --host jetson --out "$OUT"; assert_gone "$OUT" "--bogus before --host"
install -d "$W/shared"; echo other > "$W/shared/canary-gx10.json"
assert_fail_rc 2 "shared-no-host-safe" "ERROR: unknown arg: --bogus" bash "$CANARY" --out "$W/shared" --bogus
[ -f "$W/shared/canary-gx10.json" ] || { echo "unrelated receipt deleted when HOST unset!" >&2; exit 1; }
assert_fail_rc 2 "traversal-host-safe" "ERROR: unknown arg: --bogus" bash "$CANARY" --host "x/../../shared" --out "$W/shared" --bogus
[ -f "$W/shared/canary-gx10.json" ] || { echo "traversal HOST touched shared dir!" >&2; exit 1; }
install -d "$W/victim"; echo keep > "$W/victim/keep.txt"
assert_fail_rc 2 "inherited-scratch-safe" "ERROR: unknown arg: --bogus" env SCRATCH_DIR="$W/victim" bash "$CANARY" --bogus
[ -f "$W/victim/keep.txt" ] || { echo "inherited SCRATCH_DIR was deleted!" >&2; exit 1; }
install -d "$W/ro-out"; seed_pass "$W/ro-out"; chmod 0555 "$W/ro-out"
assert_fail_rc 3 "unwritable-out-dir" "FAIL [jetson] UNWRITABLE_OUT_DIR: $W/ro-out" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/ro-out"
assert_gone "$W/ro-out" "unwritable OUT_DIR"
[ ! -w "$W/ro-out" ] || { echo "ro-out permissions were not restored" >&2; exit 1; }
chmod 0755 "$W/ro-out"; seed_pass "$W/ro-out"; chmod 0555 "$W/ro-out"
install -d "$W/empty-stat-bin"; printf '#!/usr/bin/env bash\nexit 0\n' > "$W/empty-stat-bin/stat"; chmod +x "$W/empty-stat-bin/stat"
assert_fail_rc 3 "unwritable-empty-stat" "FAIL [jetson] STALE_RECEIPT_UNREMOVABLE: $W/ro-out" env PATH="$W/empty-stat-bin:$PATH" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/ro-out"
[ ! -w "$W/ro-out" ] || { echo "ro-out was chmodded despite empty stat" >&2; exit 1; }
chmod 0755 "$W/ro-out"
install -d "$W/sym-out"; echo intact > "$W/sym-target.txt"; echo intact2 > "$W/sym-sha-target.txt"
ln -s "$W/sym-target.txt" "$W/sym-out/canary-jetson.json.tmp"; ln -s "$W/sym-sha-target.txt" "$W/sym-out/canary-jetson.json.sha256.tmp"
seed_pass "$W/sym-out"
[ "$(cat "$W/sym-target.txt")" = "intact" ] || { echo "planted .tmp symlink was followed!" >&2; exit 1; }
[ "$(cat "$W/sym-sha-target.txt")" = "intact2" ] || { echo "planted .sha256.tmp symlink was followed!" >&2; exit 1; }
install -d "$W/dir-out/canary-jetson.json"
assert_fail_rc 3 "dir-receipt-unremovable" "FAIL [jetson] STALE_RECEIPT_UNREMOVABLE: $W/dir-out" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/dir-out"
[ ! -e "$W/dir-out/canary-jetson.json.tmp" ] || { echo "dir receipt leaked .tmp" >&2; exit 1; }
for hook_var in APR_BIN CANARY_JQ_BIN CANARY_SCOPE_MODE CANARY_SYSTEMD_RUN_BIN CANARY_NOW_MS_CMD CANARY_SCRATCH_ROOT CANARY_SCRATCH_TRACE CANARY_HOST_CHECK_CMD CANARY_HEAD_SHA CANARY_DISK_FREE_PCT CANARY_DISK_FREE_KB CANARY_DISK_FREE_KB_CMD CANARY_CGROUP_EVENTS; do
  o="" rc=0; o="$(env -u CANARY_ALLOW_TEST_HOOKS "${hook_var}=1" bash "$CANARY" --host jetson --out "$OUT" 2>&1)" || rc=$?
  [ "$rc" -eq 2 ] && grep -Fq "ERROR: ${hook_var} requires CANARY_ALLOW_TEST_HOOKS=1" <<<"$o" || { echo "hook gate failed for $hook_var: rc=$rc o='$o'" >&2; exit 1; }
done
echo "STALE-CLEAR PASS"
"#,
        "STALE-CLEAR PASS",
        true,
    );
}

#[test]
fn nightly_verb_canary_real_surface_golden() {
    let real_json = apr_cli::surface::emit().to_json();
    let dir = std::env::temp_dir().join(format!("apr-surf-golden-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir golden dir");
    let surf_file = dir.join("surface.json");
    std::fs::write(&surf_file, &real_json).expect("write real surface.json");
    let body = format!(
        r#"
LOGG="$W/golden.log"
G_OUT="$("${{BE[@]}}" FAKE_SURFACE_FILE="{}" FAKE_ARGV_LOG="$LOGG" bash "$CANARY" --host gpu-ada --min-verbs 10 --model "$M" --probe-35b "$PROBE" --out "$W/out-gold")"
grep -Fq "CANARY PASS [gpu-ada] verbs_run=" <<<"$G_OUT"
grep -Fq "not_measured=0 sha=abcdef1" <<<"$G_OUT"
for req_v in run inspect validate lint bench eval qa embed rerank; do grep -Fqx "$req_v $M" "$LOGG" || {{ echo "missing golden verb $req_v" >&2; exit 1; }}; done
! grep -Fqx "chat" "$LOGG"
! grep -Fqx "code" "$LOGG"
echo "GOLDEN PASS"
"#,
        surf_file.display()
    );
    run_case(&body, "GOLDEN PASS");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nightly_verb_canary_systemd_run_and_df_fallback() {
    run_case(
        r#"
install -d "$W/bin"
cat > "$W/bin/df" <<'EOF'
#!/usr/bin/env bash
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
n="$(cat "${DF_TICK}" 2>/dev/null || echo 0)"; printf '%d\n' $((n + 1)) > "${DF_TICK}"
if [ "$n" -ge 2 ]; then echo "/dev/mock 2000000 1780000 ${DF_KB2:-997376} ${DF_USE:-89%} /"
else echo "/dev/mock 2000000 1780000 ${DF_KB1:-1048576} ${DF_USE:-89%} /"; fi
EOF
chmod +x "$W/bin/df"
DF_OUT="$(PATH="$W/bin:$PATH" env CANARY_ALLOW_TEST_HOOKS=1 DF_TICK="$W/df1" APR_BIN="$FA" CANARY_HEAD_SHA=abcdef1 CANARY_SCOPE_MODE=direct CANARY_SCRATCH_ROOT="$W" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-df")"
[ "$DF_OUT" = "CANARY PASS [jetson] verbs_run=9 not_measured=0 sha=abcdef1" ] || { echo "bad df stdout '$DF_OUT'" >&2; exit 1; }
if ! grep -Fq '"disk_delta_mb":50' "$W/out-df/canary-jetson.json"; then echo "BAD_DF_DELTA50" >&2; exit 1; fi
assert_fail_rc 1 "df-lowdisk-95" "LOW_DISK: free_pct=5% < 10%" env -u CANARY_DISK_FREE_PCT -u CANARY_DISK_FREE_KB PATH="$W/bin:$PATH" DF_TICK="$W/df2" DF_USE="95%" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-df2"
assert_fail_rc 1 "df-delta-51mb" "DISK_DELTA_EXCEEDED: 51MB > 50MB" env -u CANARY_DISK_FREE_PCT -u CANARY_DISK_FREE_KB PATH="$W/bin:$PATH" DF_TICK="$W/df3" DF_KB2=996352 bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-df3"
for pair in "jetson:6G" "gpu-ada:20G" "lambda-labs:20G" "gx10:96G"; do
  h="${pair%%:*}"; cap="${pair##*:}"; log="$W/sys-${h}.log"
  H_OUT="$("${BE[@]}" CANARY_SCOPE_MODE=systemd CANARY_SYSTEMD_RUN_BIN="$FSYS" SYS_ARGV_LOG="$log" bash "$CANARY" --host "$h" --model "$M" --probe-35b "$PROBE" --out "$W/out-${h}")"
  [ "$H_OUT" = "CANARY PASS [${h}] verbs_run=9 not_measured=0 sha=abcdef1" ] || { echo "bad stdout for $h" >&2; exit 1; }
  if ! grep -q -- "--user --scope --collect -p MemoryMax=${cap} -p MemorySwapMax=0 -p RuntimeMaxSec=900 --" "$log"; then echo "BAD_SYS_ARGV" >&2; exit 1; fi
done
echo "SYSTEMD-DF PASS"
"#,
        "SYSTEMD-DF PASS",
    );
}

#[test]
fn nightly_verb_canary_model_defaults_and_fallbacks() {
    run_case(
        r#"
printf 'oom_kill 0\n' > "$W/me0"
M="$W/m.gguf"; : > "$M"; LOG="$W/argv.log"
"${BE[@]}" CANARY_CGROUP_EVENTS="$W/me0" FAKE_ARGV_LOG="$LOG" FAKE_UNSUP_STDOUT_MARKER=1 \
  bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-m" >/dev/null
for want_arg in "surface --json" "run $M" "run --gpu $PROBE" "bench $M" "bench --gpu $PROBE" "embed $M" "rerank $M"; do
  if ! grep -Fqx "$want_arg" "$LOG"; then echo "HARNESS_BROKEN: missing '$want_arg'" >&2; exit 1; fi
done
"${BE[@]}" CANARY_CGROUP_EVENTS="/nonexistent/memory.events" bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" --out "$W/out-noev" >/dev/null
if ! grep -Fq '"status":"PASS"' "$W/out-noev/canary-jetson.json"; then echo "BAD_NOEV" >&2; exit 1; fi

install -d "$W/bin" "$W/def-tmp"
cp "$FA" "$W/bin/apr"; cp "$FSYS" "$W/bin/systemd-run"
printf '#!/usr/bin/env bash\necho "1234abc"\n' > "$W/bin/git"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" > "%s/cargo.log"\n' "$W" > "$W/bin/cargo"
chmod +x "$W/bin/apr" "$W/bin/systemd-run" "$W/bin/git" "$W/bin/cargo"
PATH="$W/bin:$PATH" env -u APR_BIN -u CANARY_HEAD_SHA -u CANARY_SCOPE_MODE -u CANARY_SYSTEMD_RUN_BIN \
  CANARY_ALLOW_TEST_HOOKS=1 TMPDIR="$W/def-tmp" FAKE_SHA=1234abc CANARY_DISK_FREE_PCT=50 CANARY_DISK_FREE_KB=1048576 CANARY_SCRATCH_ROOT="$W" SYS_ARGV_LOG="$W/def-sys.log" \
  bash "$CANARY" --host jetson --model "$M" --probe-35b "$PROBE" >/dev/null
if ! grep -Fq '"git_head_sha":"1234abc"' "$W/def-tmp/canary-out/canary-jetson.json"; then echo "BAD_DEF_RECEIPT" >&2; exit 1; fi
if ! grep -q -- "--user --scope --collect -p MemoryMax=6G -p MemorySwapMax=0 -p RuntimeMaxSec=900 --" "$W/def-sys.log"; then echo "BAD_DEF_SYS" >&2; exit 1; fi
ST_OUT="$(bash "$CANARY" --self-test)"
[ "$ST_OUT" = "SELF-TEST PASS" ] || { echo "bad --self-test output: '$ST_OUT'" >&2; exit 1; }
printf '#!/usr/bin/env bash\nexit 0\n' > "$W/bin/ollama"; chmod +x "$W/bin/ollama"
EDGE_SH="$(dirname "$CANARY")/edge_fast_verbs_nightly.sh"
edge_o="" edge_rc=0; edge_o="$(PATH="$W/bin:$PATH" env -u CANARY_PROBE_35B APR="$FA" bash "$EDGE_SH" --only 6 --model "$M" --out "$W/eo" --host jetson 2>&1)" || edge_rc=$?
[ "$edge_rc" -eq 2 ] && grep -Fq "CANARY_PROBE_35B is required for verb canary" <<<"$edge_o" || { echo "edge --only 6 missing probe did not refuse: rc=$edge_rc o='$edge_o'" >&2; exit 1; }
install -d "$W/edge-root/scripts" "$W/edge-root/target/release" "$W/edge-bin"
cp "$CANARY" "$W/edge-root/scripts/nightly_verb_canary.sh"; cp "$EDGE_SH" "$W/edge-root/scripts/edge_fast_verbs_nightly.sh"
cp "$FA" "$W/edge-root/target/release/apr"; cp "$FSYS" "$W/edge-bin/systemd-run"; cp "$W/bin/ollama" "$W/edge-bin/ollama"; cp "$W/bin/git" "$W/edge-bin/git"
printf '#!/usr/bin/env bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted on"\necho "/dev/mock 2000000 1000000 1000000 50%% /"\n' > "$W/edge-bin/df"; chmod +x "$W/edge-bin/df"
cat > "$W/edge-surf.json" <<'JSON'
{"schema":"apr-cli-surface/v1.1","commands":[{"path":["run"],"key":"run","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"},{"long":"gpu"}]},{"path":["inspect"],"key":"inspect","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["validate"],"key":"validate","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["lint"],"key":"lint","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["bench"],"key":"bench","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["eval"],"key":"eval","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["qa"],"key":"qa","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["profile"],"key":"profile","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["tensors"],"key":"tensors","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]},{"path":["check"],"key":"check","hidden":false,"foreign":false,"leaf":true,"args":[{"role":"model"}]}]}
JSON
PATH="$W/edge-bin:$PATH" env -u APR_BIN -u CANARY_ALLOW_TEST_HOOKS FAKE_SHA=1234abc FAKE_SURFACE_FILE="$W/edge-surf.json" SYS_ARGV_LOG="$W/edge-sys.log" CANARY_PROBE_35B="$PROBE" \
  bash "$W/edge-root/scripts/edge_fast_verbs_nightly.sh" --only 6 --model "$M" --out "$W/eo-ok" --host jetson >/dev/null
grep -Fq '"verbs_run":10,"not_measured":0,"oom_kill":0' "$W/eo-ok/verb-canary/canary-jetson.json"
echo "EXTRAS PASS"
"#,
        "EXTRAS PASS",
    );
}

#[test]
fn canary_base_command_pins_tmpdir_to_tmp() {
    let cmd = canary_base_command(std::path::Path::new("/bin/true"), "true");
    let tmpdir = cmd
        .get_envs()
        .find(|(k, _)| *k == std::ffi::OsStr::new("TMPDIR"))
        .and_then(|(_, v)| v);
    assert_eq!(
        tmpdir,
        Some(std::ffi::OsStr::new("/tmp")),
        "canary_base_command must pin TMPDIR=/tmp independent of ambient env"
    );
}

#[test]
fn setup_guards_and_creates_nested_tmpdir() {
    let base_tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&base_tmp).expect("ensure CARGO_TARGET_TMPDIR exists");

    // 1. Existing dir short-circuit (stub install exits 99 on PATH).
    let stub_dir = base_tmp.join(format!("canary-stub-install-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&stub_dir);
    std::fs::create_dir_all(&stub_dir).expect("create stub bin dir");
    let stub_install = stub_dir.join("install");
    std::fs::write(&stub_install, "#!/bin/sh\nexit 99\n").expect("write stub install");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub_install, std::fs::Permissions::from_mode(0o755))
            .expect("chmod stub install");
    }
    let path_env = format!(
        "{}:{}",
        stub_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let existing_out = Command::new("bash")
        .arg("-c")
        .arg(format!("{SETUP}\necho SKIPPED_INSTALL_OK"))
        .env("TMPDIR", "/tmp")
        .env("PATH", &path_env)
        .output()
        .expect("spawn bash with stub install");
    let _ = std::fs::remove_dir_all(&stub_dir);
    assert!(
        existing_out.status.success()
            && String::from_utf8_lossy(&existing_out.stdout).contains("SKIPPED_INSTALL_OK"),
        "SETUP must skip install -d when $WR already exists: rc={:?} stderr={}",
        existing_out.status.code(),
        String::from_utf8_lossy(&existing_out.stderr)
    );

    // 2. Two-level nonexistent TMPDIR (<root>/a/b): kills `install -d` -> `mkdir`.
    let missing_root = base_tmp.join(format!("canary-missing-wr-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&missing_root);
    let missing = missing_root.join("a").join("b");
    assert!(!missing_root.exists(), "missing root must not pre-exist");
    let out = Command::new("bash")
        .arg("-c")
        .arg(format!("{SETUP}\n[ -d \"$WR\" ] && echo CREATED_OK"))
        .env("TMPDIR", &missing)
        .output()
        .expect("spawn bash");
    let created = missing.is_dir();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let _ = std::fs::remove_dir_all(&missing_root);
    assert!(
        out.status.success() && created && stdout.contains("CREATED_OK"),
        "SETUP must create nested nonexistent TMPDIR via install -d: stdout={stdout} stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 3. Regular-file TMPDIR fails inside install -d before mktemp (locale-independent).
    let file_wr = base_tmp.join(format!("canary-file-wr-{}", std::process::id()));
    std::fs::write(&file_wr, b"not a dir").expect("create regular file");
    let file_out = Command::new("bash")
        .arg("-c")
        .arg(format!("{SETUP}\necho SHOULD_NOT_REACH"))
        .env("TMPDIR", &file_wr)
        .output()
        .expect("spawn bash");
    let _ = std::fs::remove_file(&file_wr);
    let file_err = String::from_utf8_lossy(&file_out.stderr);
    let file_stdout = String::from_utf8_lossy(&file_out.stdout);
    assert!(
        !file_out.status.success()
            && !file_stdout.contains("SHOULD_NOT_REACH")
            && !file_err.contains("mktemp"),
        "regular-file TMPDIR must fail inside install -d: stdout={file_stdout} stderr={file_err}"
    );
}

#[test]
fn run_case_inner_pins_tmpdir_to_tmp() {
    if std::env::var("CANARY_PIN_SUBPROC").as_deref() == Ok("1") {
        run_case_inner(
            r#"[ "$TMPDIR" = "/tmp" ] && [ "${CANARY_ENV_SENTINEL:-}" = "keep_me" ] && echo "RUN_CASE_TMPDIR_OK""#,
            "RUN_CASE_TMPDIR_OK",
            false,
        );
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .arg("--exact")
        .arg("run_case_inner_pins_tmpdir_to_tmp")
        .env("CANARY_PIN_SUBPROC", "1")
        .env("TMPDIR", "/nonexistent-ambient-tmpdir")
        .env("CANARY_ENV_SENTINEL", "keep_me")
        .output()
        .expect("spawn self test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "host-independent TMPDIR=/tmp + env preservation check failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn out_dir_normalizes_relative_preserves_absolute_and_rejects_bad() {
    let canary = repo_root().join("scripts/nightly_verb_canary.sh");
    let base_tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let dir = base_tmp.join(format!("canary-out-norm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test dir");
    let rel_file = dir.join("rel_file");
    let dot_file = dir.join("rel.d");
    let abs_file = dir.join("abs_file");
    std::fs::write(&rel_file, b"x").expect("write rel_file");
    std::fs::write(&dot_file, b"x").expect("write rel.d");
    std::fs::write(&abs_file, b"x").expect("write abs_file");
    let scr = dir.join("scr");

    let clean_bash = || {
        let mut cmd = Command::new("bash");
        for (k, _) in std::env::vars() {
            if k == "APR_BIN" || k.starts_with("CANARY_") {
                cmd.env_remove(&k);
            }
        }
        cmd
    };

    // 1. Relative --out (plain & single-dot) is normalized to $PWD/<rel> (kills *..*->*.*).
    for (name, path) in [("rel_file", &rel_file), ("rel.d", &dot_file)] {
        let rel = clean_bash()
            .arg(&canary)
            .args(["--host", "jetson", "--out", name, "--model"])
            .arg(&canary)
            .current_dir(&dir)
            .env("CANARY_ALLOW_TEST_HOOKS", "1")
            .env("CANARY_SCRATCH_ROOT", &scr)
            .output()
            .expect("run relative --out");
        let rel_err = String::from_utf8_lossy(&rel.stderr);
        assert!(
            !rel.status.success() && rel_err.contains(path.to_string_lossy().as_ref()),
            "relative --out '{name}' must normalize to PWD/{name}: stderr={rel_err}"
        );
    }

    // 2. Absolute --out is NOT prefixed with $PWD (kills /*)->PWD-prefix mutant).
    let abs = clean_bash()
        .arg(&canary)
        .args(["--host", "jetson", "--out"])
        .arg(&abs_file)
        .arg("--model")
        .arg(&canary)
        .current_dir(&dir)
        .env("CANARY_ALLOW_TEST_HOOKS", "1")
        .env("CANARY_SCRATCH_ROOT", &scr)
        .output()
        .expect("run absolute --out");
    let abs_err = String::from_utf8_lossy(&abs.stderr);
    let doubled = format!("{}/{}", dir.display(), abs_file.display());
    assert!(
        !abs.status.success()
            && abs_err.contains(abs_file.to_string_lossy().as_ref())
            && !abs_err.contains(&doubled)
            && !abs_err.contains("//"),
        "absolute --out must not get PWD prefix: stderr={abs_err}"
    );

    // 3. Empty and .. --out paths are rejected with rc=2 (strip ambient APR_BIN/CANARY_*).
    for bad in ["", "/tmp/a/../b"] {
        let out = clean_bash()
            .arg(&canary)
            .args(["--host", "jetson", "--out", bad, "--model"])
            .arg(&canary)
            .output()
            .expect("run bad --out");
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "bad --out '{bad}': {err}");
        assert!(
            err.contains("invalid --out path"),
            "bad --out '{bad}': {err}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The `now_ms` awk program must not print through `%d`. mawk caps `%d` at 2147483647, about
/// 24.9 days of uptime in ms, so on a host up longer than that every reading is the same and
/// the elapsed time is 0. The program is taken out of the real script and run under each awk
/// that is installed.
#[test]
fn nightly_verb_canary_now_ms_survives_mawk_uptime_range() {
    use std::io::Write;
    use std::process::Stdio;
    let script = std::fs::read_to_string(repo_root().join("scripts/nightly_verb_canary.sh"))
        .expect("read scripts/nightly_verb_canary.sh");
    let line = script
        .lines()
        .find(|l| l.starts_with("now_ms() "))
        .expect("now_ms line");
    assert!(
        !line.contains("%d"),
        "now_ms must not print through %d (mawk caps it at 2147483647): {line}"
    );
    let start = line.find("awk '").expect("awk program in now_ms") + "awk '".len();
    let end = start + line[start..].find('\'').expect("end of awk program");
    let prog = &line[start..end];
    let mut ran = 0;
    for awk in ["awk", "mawk"] {
        let child = Command::new(awk)
            .arg(prog)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn();
        let Ok(mut child) = child else {
            continue;
        };
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(b"4661943.74 1.0\n")
            .expect("write input");
        let out = child.wait_with_output().expect("wait for awk");
        assert!(out.status.success(), "{awk} failed: {out:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "4661943740",
            "{awk} truncated the uptime reading"
        );
        ran += 1;
    }
    assert!(ran >= 1, "no awk found to run the now_ms program");
}
