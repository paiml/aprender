use super::*;

#[test]
fn test_find_apr_binary() {
    let result = find_apr_binary();
    if result.is_err() && std::env::var("CI").is_ok() {
        return; // apr binary not installed in CI
    }
    assert!(result.is_ok(), "apr binary should be on PATH: {result:?}");
}

// ═══ #2384: `apr code` must launch ITSELF, not a $PATH-resolved `apr` ═══
//
// Field defect: `apr code` from a freshly installed 0.63.0 spawned
// `/home/noah/.local/bin/apr` (0.60.0) as its inference backend, because
// `find_apr_binary` was a bare `which::which("apr")`.

/// Write an executable `/bin/sh` script at `path` that prints `marker`.
#[cfg(unix)]
/// Every marker binary is written under one lock. `fork(2)` gives the child
/// every open descriptor of the whole test process, so a sibling still inside
/// `write_marker_bin` hands a forked child a write-open descriptor on its own
/// marker. Measured in a clean-room `cargo test --workspace --lib`
/// (CARGO_BUILD_JOBS=2): 1 failure in 39,833 tests, this test, ETXTBSY.
static MARKER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// THE LOCK WAS NOT ENOUGH, AND COULD NOT BE.
///
/// It serialises `write_marker_bin` against `spawn_marker`, which only covers
/// forks made by THESE two functions. ETXTBSY is refused by `exec` when *any*
/// process anywhere holds the file open for writing — and every other test in
/// this binary that spawns a child forks too, inheriting the write descriptor
/// for the window between `fork` and its own `exec`. Nothing this module locks
/// can close that.
///
/// Measured: coverage-nightly has been red on this single test every night
/// (#3185), 5971 passed / 1 failed, `Os { code: 26, kind: ExecutableFileBusy }`.
/// It is near-certain under `cargo llvm-cov` — instrumented runs spawn far more
/// children — and rare enough elsewhere to look like a flake.
///
/// So do not exec the file that was just written. `/bin/sh <script>` runs the
/// script's CONTENT without `exec`ing that inode, which is what the assertion
/// actually cares about: that the resolved path is the SELF marker and not the
/// PATH one. A retry loop would have hidden a race instead of removing it.
fn spawn_marker(path: &std::path::Path) -> std::process::Output {
    std::process::Command::new("/bin/sh").arg(path).output().expect("spawn resolved backend")
}

fn write_marker_bin(path: &std::path::Path, marker: &str) {
    let _g = MARKER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::Write;
    let mut f = std::fs::File::create(path).expect("create marker bin");
    writeln!(f, "#!/bin/sh").expect("shebang");
    writeln!(f, "echo {marker}").expect("body");
    f.sync_all().expect("sync");
    drop(f);
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).expect("chmod");
}

/// FALSIFIER (#2384): with a *different* `apr` reachable through the PATH
/// lookup, resolution must still pick the running executable — and executing
/// the resolved path must produce the self binary's output, not the PATH
/// one's. Before the fix, `find_apr_binary` never consulted `current_exe`
/// and always returned the PATH candidate.
#[test]
#[cfg(unix)]
fn falsify_2384_self_wins_over_path_lookup() {
    // Unique per process: a fixed path lets two concurrent runs of this test
    // binary delete each other's shim mid-flight.
    let dir =
        std::env::temp_dir().join(format!("aprender-orchestrate-2384-self-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("self")).expect("mkdir self");
    std::fs::create_dir_all(dir.join("path")).expect("mkdir path");

    let self_apr = dir.join("self").join("apr");
    let path_apr = dir.join("path").join("apr");
    write_marker_bin(&self_apr, "SELF-0.63.0");
    write_marker_bin(&path_apr, "PATH-0.60.0");

    let resolved = resolve_apr_binary(None, Some(self_apr.clone()), || Some(path_apr.clone()))
        .expect("resolution must succeed");
    assert_eq!(
        resolved,
        self_apr,
        "must launch the running executable, got {}",
        resolved.display()
    );

    let out = spawn_marker(&resolved);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "SELF-0.63.0",
        "the backend that runs must be the binary the user invoked"
    );
}

/// The field bug's two binaries share a basename and differ only by
/// directory, so a basename comparison would have passed while the defect was
/// live. Resolution must preserve the full path.
#[test]
fn falsify_2384_resolution_preserves_the_directory() {
    let installed = std::path::PathBuf::from("/opt/release-0.63.0/bin/apr");
    let stale = std::path::PathBuf::from("/home/user/.local/bin/apr");
    let resolved = resolve_apr_binary(None, Some(installed.clone()), || Some(stale.clone()))
        .expect("resolution must succeed");
    assert_eq!(resolved, installed);
    assert_ne!(resolved, stale);
}

/// A host process that is not `apr` (the `batuta` library embedded elsewhere,
/// or this very test harness) must still fall back to `$PATH`.
#[test]
fn falsify_2384_non_apr_host_falls_back_to_path() {
    let harness = std::path::PathBuf::from("/w/target/debug/deps/batuta-1a2b3c4d");
    let on_path = std::path::PathBuf::from("/usr/bin/apr");
    assert_eq!(
        resolve_apr_binary(None, Some(harness), || Some(on_path.clone())),
        Some(on_path.clone())
    );
    assert_eq!(resolve_apr_binary(None, None, || Some(on_path.clone())), Some(on_path));
    // Nothing anywhere → None, which `find_apr_binary` maps to an error.
    assert_eq!(resolve_apr_binary(None, None, || None), None);
}

/// Near-miss names are not the `apr` CLI.
#[test]
fn falsify_2384_similar_names_are_not_apr() {
    let on_path = std::path::PathBuf::from("/usr/bin/apr");
    for name in ["apr-cli", "aprender", "batuta", "aprx"] {
        let exe = std::path::PathBuf::from("/usr/bin").join(name);
        assert_eq!(
            resolve_apr_binary(None, Some(exe), || Some(on_path.clone())),
            Some(on_path.clone()),
            "{name} must not be mistaken for the apr binary"
        );
    }
}

/// `$APR_BIN` overrides everything; an exported-but-empty value is ignored.
#[test]
fn falsify_2384_explicit_override_wins() {
    let exe = std::path::PathBuf::from("/opt/bin/apr");
    let on_path = std::path::PathBuf::from("/usr/bin/apr");
    assert_eq!(
        resolve_apr_binary(
            Some(std::ffi::OsString::from("/mock/apr")),
            Some(exe.clone()),
            || Some(on_path.clone())
        ),
        Some(std::path::PathBuf::from("/mock/apr"))
    );
    assert_eq!(
        resolve_apr_binary(Some(std::ffi::OsString::new()), Some(exe.clone()), || Some(on_path)),
        Some(exe)
    );
    assert_eq!(APR_BIN_ENV, "APR_BIN");
}

#[test]
fn test_privacy_tier_is_sovereign() {
    assert_eq!(PrivacyTier::Sovereign, PrivacyTier::Sovereign);
}

// ═══ FALSIFY-CT-003: strip_thinking_blocks contract (PMAT-187) ═══

#[test]
fn falsify_ct_003_strips_closing_think_tag() {
    assert_eq!(strip_thinking_blocks("</think>\n\n4"), "4");
}

#[test]
fn falsify_ct_003_strips_full_think_block() {
    assert_eq!(strip_thinking_blocks("<think>reasoning here</think>answer"), "answer");
}

#[test]
fn falsify_ct_003_strips_repeated_closing_tags() {
    let result = strip_thinking_blocks("</think></think></think>");
    assert!(!result.contains("</think>"), "must strip all </think> tags");
}

#[test]
fn falsify_ct_003_preserves_clean_text() {
    assert_eq!(strip_thinking_blocks("clean text"), "clean text");
}

#[test]
fn falsify_ct_003_strips_mixed_content() {
    let result = strip_thinking_blocks("<think>x</think>y</think>z");
    assert!(!result.contains("<think>"), "no <think> tags");
    assert!(!result.contains("</think>"), "no </think> tags");
    assert!(result.contains('y'), "content between tags preserved");
    assert!(result.contains('z'), "trailing content preserved");
}

#[test]
fn falsify_ct_003_strips_multiline_think_block() {
    let input = "<think>\nline1\nline2\n</think>\nAnswer: 42";
    assert_eq!(strip_thinking_blocks(input), "Answer: 42");
}

#[test]
fn falsify_ct_003_handles_empty_input() {
    assert_eq!(strip_thinking_blocks(""), "");
}

#[test]
fn falsify_ct_003_handles_only_think_tags() {
    assert_eq!(strip_thinking_blocks("<think></think>"), "");
}

// ═══ http-api-v1 contract: request/response schema (PMAT-189) ═══

fn build_body_test(
    model_name: &str,
    request: &crate::agent::driver::CompletionRequest,
) -> serde_json::Value {
    use crate::agent::driver::Message;
    let mut messages = Vec::new();
    if let Some(ref system) = request.system {
        let compact_system = system
            .find("\n\n## Available Tools")
            .map(|i| &system[..i])
            .unwrap_or(system)
            .to_string();
        messages.push(serde_json::json!({"role": "system", "content": compact_system}));
    }
    for msg in &request.messages {
        match msg {
            Message::User(text) => {
                messages.push(serde_json::json!({"role": "user", "content": text}));
            }
            Message::Assistant(text) => {
                messages.push(serde_json::json!({"role": "assistant", "content": text}));
            }
            Message::AssistantToolUse(call) => messages.push(serde_json::json!({
                "role": "assistant",
                "content": format!("<tool_call>\n{}\n</tool_call>",
                    serde_json::json!({"name": call.name, "input": call.input}))
            })),
            Message::ToolResult(result) => messages.push(serde_json::json!({
                "role": "user",
                "content": format!("<tool_result>\n{}\n</tool_result>", result.content)
            })),
            _ => {}
        }
    }
    let max_tokens = request.max_tokens.min(1024);
    serde_json::json!({
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": request.temperature,
        "stream": false
    })
}

fn make_request(
    system: Option<&str>,
    messages: Vec<crate::agent::driver::Message>,
    max_tokens: u32,
) -> crate::agent::driver::CompletionRequest {
    crate::agent::driver::CompletionRequest {
        model: "test".into(),
        system: system.map(String::from),
        messages,
        max_tokens,
        temperature: 0.0,
        tools: vec![],
    }
}

#[test]
fn falsify_http_001_body_valid_json() {
    use crate::agent::driver::Message;
    let req = make_request(Some("You are helpful."), vec![Message::User("Hello".into())], 256);
    let body = build_body_test("qwen3-1.7b", &req);
    assert!(body.is_object());
    assert_eq!(body["model"], "qwen3-1.7b");
    assert!(body["messages"].is_array());
    assert_eq!(body["stream"], false);
    assert!(body["max_tokens"].as_u64().unwrap() <= 1024);
}

#[test]
fn falsify_http_001_system_prompt_first() {
    use crate::agent::driver::Message;
    let req = make_request(Some("System prompt."), vec![Message::User("Hi".into())], 128);
    let body = build_body_test("test", &req);
    let msgs = body["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["role"], "system");
    assert!(msgs[0]["content"].as_str().unwrap().contains("System prompt"));
    assert_eq!(msgs[1]["role"], "user");
}

#[test]
fn falsify_http_001_max_tokens_cap() {
    use crate::agent::driver::Message;
    let req = make_request(None, vec![Message::User("Hi".into())], 4096);
    let body = build_body_test("test", &req);
    assert_eq!(body["max_tokens"].as_u64().unwrap(), 1024, "PMAT-170: capped at 1024");
}

#[test]
fn falsify_http_001_tool_call_format() {
    use crate::agent::driver::{Message, ToolCall, ToolResultMsg};
    let req = make_request(
        None,
        vec![
            Message::User("List files".into()),
            Message::AssistantToolUse(ToolCall {
                id: "1".into(),
                name: "glob".into(),
                input: serde_json::json!({"pattern": "src/**/*.rs"}),
            }),
            Message::ToolResult(ToolResultMsg {
                tool_use_id: "1".into(),
                content: "src/main.rs".into(),
                is_error: false,
            }),
        ],
        256,
    );
    let body = build_body_test("test", &req);
    let msgs = body["messages"].as_array().unwrap();
    assert!(msgs[1]["content"].as_str().unwrap().contains("<tool_call>"));
    assert!(msgs[2]["content"].as_str().unwrap().contains("<tool_result>"));
}

// ═══ FALSIFY-1712: PR_SET_PDEATHSIG orphan reaping ═══
//
// Issue #1712: `apr code` spawns `apr serve` as a child. If `apr code` is
// killed (timeout, SIGTERM, panic), the child must be reaped — not orphaned
// with 3GB RSS.
//
// We can't easily kill the test process itself, so instead we verify the
// helper installs a `pre_exec` hook that calls `prctl(PR_SET_PDEATHSIG)`.
// The end-to-end behaviour is verified by spawning a `sleep` child with the
// same hook from a short-lived parent shell and asserting the child dies.

#[cfg(target_os = "linux")]
#[test]
fn falsify_1712_pdeathsig_helper_installs_pre_exec() {
    // The helper must not panic on a fresh Command.
    let mut cmd = std::process::Command::new("/bin/true");
    super::configure_parent_death_signal(&mut cmd);
    // Spawning must succeed — pre_exec hook is well-formed.
    let mut child = cmd.spawn().expect("spawn /bin/true with pdeathsig");
    let status = child.wait().expect("wait /bin/true");
    assert!(status.success(), "/bin/true should exit 0 with PR_SET_PDEATHSIG set");
}

#[cfg(target_os = "linux")]
#[test]
fn falsify_1712_pdeathsig_actually_set_in_child() {
    // Direct verification: spawn python3 in the child and have it call
    // `prctl(PR_GET_PDEATHSIG, ...)` to read back the value our pre_exec
    // hook just set. If our hook ran correctly, the child reports SIGTERM
    // (15); without the hook it would report 0.
    //
    // We use python3 instead of /proc/self/status because the latter does
    // not expose `PDeathSig` on all kernel versions (Ubuntu 6.8 omits it).
    if std::process::Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipping: python3 not available");
        return;
    }

    // PR_GET_PDEATHSIG = 2 (Linux <sys/prctl.h>).
    let script = "import ctypes; libc=ctypes.CDLL('libc.so.6'); \
                  v=ctypes.c_int(0); libc.prctl(2, ctypes.byref(v)); \
                  print(v.value)";

    let mut cmd = std::process::Command::new("python3");
    cmd.arg("-c").arg(script).stdout(std::process::Stdio::piped());
    super::configure_parent_death_signal(&mut cmd);

    let output = cmd.output().expect("spawn python3");
    assert!(output.status.success(), "python3 exited nonzero: {:?}", output.status);

    let reported: i32 = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .expect("python3 should print an integer");

    assert_eq!(
        reported,
        libc::SIGTERM,
        "FALSIFY-1712: child PR_GET_PDEATHSIG returned {reported}, expected SIGTERM (15). \
         prctl(PR_SET_PDEATHSIG) did not stick across exec — orphan-reaping is broken."
    );
}

#[test]
fn falsify_http_001_strips_verbose_keeps_compact() {
    use crate::agent::driver::Message;
    let sys = "Helpful.\n\n## Tools\n| t | u |\n\n## Available Tools\n{big json}";
    let req = make_request(Some(sys), vec![Message::User("Hi".into())], 128);
    let body = build_body_test("test", &req);
    let c = body["messages"][0]["content"].as_str().unwrap();
    assert!(c.contains("## Tools"), "compact table preserved (PMAT-176)");
    assert!(!c.contains("## Available Tools"), "verbose section stripped");
}

// PR #1781 — `compute_ready_timeout_secs` tests.
//
// Fixes the hardcoded 30s startup-readiness timeout that blocked
// large MoE GGUFs (e.g. Qwen3-Coder-30B at 18.5 GB) and models with
// fp16 prefill weight prewarming (#4313) from becoming ready in the
// SubprocessDriver. Resolver supports `APR_SERVE_READY_TIMEOUT_S` env
// override + size-aware default (90s baseline + 1s per 500 MB above 2 GB).

use super::compute_ready_timeout_secs;

#[test]
fn ready_timeout_env_override_takes_precedence() {
    // Env override beats size-aware default (including 2.8 GB model with 91s default).
    assert_eq!(compute_ready_timeout_secs(Some(50_000_000_000), Some("5")), 5);
    assert_eq!(compute_ready_timeout_secs(Some(2_800_u64 * 1024 * 1024), Some("15")), 15);
    assert_eq!(compute_ready_timeout_secs(None, Some("120")), 120);
}

#[test]
fn ready_timeout_env_override_clamped_to_minimum() {
    // 0 → clamped to 1 (avoid pathological zero-budget case).
    assert_eq!(compute_ready_timeout_secs(None, Some("0")), 1);
}

#[test]
fn ready_timeout_env_override_invalid_falls_through_to_default() {
    // Non-integer → fall back to size-aware default.
    assert_eq!(compute_ready_timeout_secs(None, Some("abc")), 90);
    assert_eq!(compute_ready_timeout_secs(None, Some("")), 90);
}

#[test]
fn ready_timeout_small_model_keeps_baseline() {
    // 1 GB ≤ 2 GB free band → baseline 90s.
    assert_eq!(compute_ready_timeout_secs(Some(1 * 1024 * 1024 * 1024), None), 90);
    // 2 GB exactly → baseline.
    assert_eq!(compute_ready_timeout_secs(Some(2 * 1024 * 1024 * 1024), None), 90);
}

#[test]
fn ready_timeout_scales_with_model_size() {
    // 2.8 GiB (e.g. Qwen3.5-4B-UD-Q4_K_XL with fp16 prefill prewarm):
    // 752 MiB above 2 GiB free band → 1 extra second → 91s (previously 31s).
    let qwen35_4b_size = 2_800_u64 * 1024 * 1024;
    assert_eq!(compute_ready_timeout_secs(Some(qwen35_4b_size), None), 91);
    // 4 GB: 2 GB above free band → 4 extra seconds (4 × 500 MB) → 94s.
    assert_eq!(compute_ready_timeout_secs(Some(4 * 1024 * 1024 * 1024), None), 94);
    // 18 GB (Qwen3-Coder-30B Q4_K_M): 16 GB above free band → 32 extra → 122s.
    let qwen3_size = 18_u64 * 1024 * 1024 * 1024;
    assert_eq!(compute_ready_timeout_secs(Some(qwen3_size), None), 122);
    // 30 GB hypothetical: 28 GB above free band ÷ 500 MB per extra second
    // = 57 extra (integer division of 28*1024 MB / 500 MB), → 147s total.
    assert_eq!(compute_ready_timeout_secs(Some(30 * 1024 * 1024 * 1024), None), 147);
}

#[test]
fn ready_timeout_unknown_size_falls_back_to_baseline() {
    // model_size_bytes = None (stat failed) → 90s baseline.
    assert_eq!(compute_ready_timeout_secs(None, None), 90);
}

#[test]
fn ready_timeout_env_override_works_when_size_unknown() {
    // Env override always wins, regardless of size knowledge.
    assert_eq!(compute_ready_timeout_secs(None, Some("60")), 60);
}

#[test]
fn ready_timeout_qwen3_coder_30b_real_size() {
    // Real M260 measurement: Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
    // is 18,556,689,568 bytes. Size-aware default must exceed the 90s
    // baseline by at least 20s (121s actual).
    let actual_bytes = 18_556_689_568_u64;
    let secs = compute_ready_timeout_secs(Some(actual_bytes), None);
    assert!(
        secs >= 110,
        "Qwen3-Coder-30B (18.5 GB) must get >= 110s budget (90s baseline + size scaling); got {secs}s — fix paiml/claude-code-parity-apr M260"
    );
    assert!(secs <= 150, "Default scaling must not exceed reasonable max; got {secs}s");
}

#[cfg(unix)]
#[test]
fn wait_for_ready_slow_start_40s_passes() {
    let qwen35_4b_size = 2_800_u64 * 1024 * 1024;
    let budget_secs = compute_ready_timeout_secs(Some(qwen35_4b_size), None);
    assert_eq!(budget_secs, 91);

    let mut d = AprServeDriver {
        base_url: "http://127.0.0.1:19384".into(),
        model_name: "test".into(),
        _child: std::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn stand-in child"),
        context_window_size: 4096,
        model_size_bytes: Some(qwen35_4b_size),
        max_tokens_override: None,
        think: None,
        requested_gpu: true,
        backend_tally: BackendTally::default(),
    };

    let sim_secs = std::cell::Cell::new(0u64);
    let res = d.wait_for_ready_with(
        budget_secs,
        "127.0.0.1:19384",
        || std::time::Duration::from_secs(sim_secs.get()),
        || sim_secs.get() >= 40,
        || sim_secs.set(sim_secs.get() + 1),
    );
    assert!(res.is_ok(), "40s slow start must pass under {budget_secs}s budget: {res:?}");
    assert_eq!(sim_secs.get(), 40);

    // Confirm the same 40s slow start would fail under the old 31s budget.
    let sim_secs_old = std::cell::Cell::new(0u64);
    let err = d
        .wait_for_ready_with(
            31,
            "127.0.0.1:19384",
            || std::time::Duration::from_secs(sim_secs_old.get()),
            || sim_secs_old.get() >= 40,
            || sim_secs_old.set(sim_secs_old.get() + 1),
        )
        .expect_err("40s slow start must time out under 31s budget");
    assert!(
        err.to_string().contains("did not become ready within 31s"),
        "unexpected timeout error: {err}"
    );
}

#[cfg(unix)]
#[test]
fn wait_for_ready_dead_server_fails_within_2s_with_stderr_tail() {
    let port = reserve_port().expect("reserve unused port");
    let addr = format!("127.0.0.1:{port}");
    let sock_addr: std::net::SocketAddr = addr.parse().expect("parse addr");
    // Emit >5 KiB of startup noise before the fatal last line so we prove
    // drain_stderr_eof captures the tail rather than the first 2 KiB.
    let child = std::process::Command::new("sh")
        .args([
            "-c",
            "i=1; while [ $i -le 120 ]; do echo \"startup noise line $i xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\" >&2; i=$((i+1)); done; echo \"FATAL: simulated cuda startup failure\" >&2; exit 7",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn dying child");

    let mut d = AprServeDriver {
        base_url: format!("http://{addr}"),
        model_name: "test".into(),
        _child: child,
        context_window_size: 4096,
        model_size_bytes: Some(2_800_u64 * 1024 * 1024),
        max_tokens_override: None,
        think: None,
        requested_gpu: true,
        backend_tally: BackendTally::default(),
    };

    let wall_start = std::time::Instant::now();
    let err = d
        .wait_for_ready_with(
            91,
            &addr,
            || wall_start.elapsed(),
            || {
                std::net::TcpStream::connect_timeout(
                    &sock_addr,
                    std::time::Duration::from_millis(200),
                )
                .is_ok()
            },
            || std::thread::sleep(std::time::Duration::from_millis(200)),
        )
        .expect_err("dead server must fail immediately");
    let wall_elapsed = wall_start.elapsed();
    let msg = err.to_string();
    assert!(
        wall_elapsed < std::time::Duration::from_secs(2),
        "dead server took {wall_elapsed:?} (must fail within 2s, not wait 91s)"
    );
    assert!(msg.contains("exited"), "expected exit status in error: {msg}");
    assert!(
        msg.contains("FATAL: simulated cuda startup failure"),
        "expected last stderr line in error: {msg}"
    );
}

// ═══ #3978: `apr code` passes the backend, length and port through ═══
//
// It hardcoded `apr serve run … --gpu`, capped every request at 1024 tokens with
// no flag to pin it, and asked for port `19384 + pid % 1000`, so two sessions
// whose pids agreed mod 1000 fought over one port.

#[test]
fn f3978_cpu_backend_launches_no_gpu_and_never_gpu() {
    let opts = ServeLaunchOptions { backend: ServeBackend::Cpu, max_tokens: None, think: None };
    let args = serve_args(std::path::Path::new("/m/x.gguf"), 4242, &opts);
    assert!(args.iter().any(|a| a == "--no-gpu"), "cpu lane must pass --no-gpu: {args:?}");
    assert!(!args.iter().any(|a| a == "--gpu"), "cpu lane must NOT pass --gpu: {args:?}");
    assert_eq!(&args[..3], ["serve", "run", "/m/x.gguf"]);
    let port = args.iter().position(|a| a == "--port").expect("--port present");
    assert_eq!(args[port + 1], "4242");
}

#[test]
fn f3978_default_backend_is_still_gpu() {
    let args = serve_args(std::path::Path::new("m.gguf"), 1, &ServeLaunchOptions::default());
    assert!(args.iter().any(|a| a == "--gpu") && !args.iter().any(|a| a == "--no-gpu"), "{args:?}");
}

#[test]
fn f3978_reserved_port_is_never_one_a_listener_holds() {
    // Hold a port; every reservation made while it is held must avoid it. The old
    // pid-derived port is the SAME value on every call from one process, so it
    // fails the "two reservations differ" half of this at once.
    let held = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let held_port = held.local_addr().expect("addr").port();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..16 {
        let p = reserve_port().expect("reserve");
        assert_ne!(p, 0);
        assert_ne!(p, held_port, "reserved a port a live listener holds");
        seen.insert(p);
    }
    assert!(seen.len() > 1, "16 reservations returned one port: {seen:?}");
}

#[test]
fn f3978_port_race_is_recognised_for_relaunch() {
    assert!(is_addr_in_use("apr serve exited with exit status: 1 during startup\nsubprocess stderr:\nError: Address already in use (os error 98)"));
    assert!(is_addr_in_use("bind: AddrInUse"));
    assert!(!is_addr_in_use(
        "apr serve exited with exit status: 1 during startup\nsubprocess stderr:\nmodel not found"
    ));
}

#[test]
fn f3978_max_tokens_override_is_exact_and_uncapped() {
    assert_eq!(effective_max_tokens(Some(3072), 4096, None), 3072, "the override is uncapped");
    assert_eq!(
        effective_max_tokens(Some(64), 4096, Some("16")),
        64,
        "the override beats the env cap"
    );
    assert_eq!(effective_max_tokens(None, 4096, None), 1024, "no override: PMAT-170 cap");
    assert_eq!(effective_max_tokens(None, 4096, Some("100")), 100);
    assert_eq!(effective_max_tokens(None, 50, None), 50);
}

/// One HTTP/1.1 exchange on `l`: read the request, answer 200 with `body`.
fn answer_once(l: &std::net::TcpListener, body: &str) {
    use std::io::{BufRead, Read, Write};
    let (stream, _) = l.accept().expect("accept");
    let mut r = std::io::BufReader::new(stream);
    let mut len = 0;
    loop {
        let mut line = String::new();
        r.read_line(&mut line).expect("request header");
        if line.trim_end().is_empty() {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().expect("content-length");
        }
    }
    let mut request = vec![0; len];
    r.read_exact(&mut request).expect("request body");
    let mut s = r.into_inner();
    write!(
        s,
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("reply");
}

/// What a `--gpu` driver reports after one completion per `used_gpu` value
/// (`None`: the body carries no `used_gpu`, as serve's Qwen3.5 route did).
async fn observed_after(used_gpu: &[Option<bool>]) -> Option<BackendReport> {
    let l = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let base_url = format!("http://{}", l.local_addr().expect("addr"));
    let bodies: Vec<String> = used_gpu
        .iter()
        .map(|u| {
            let field = u.map_or(String::new(), |g| format!(r#","used_gpu":{g}"#));
            format!(r#"{{"choices":[{{"message":{{"content":"ok"}}}}]{field}}}"#)
        })
        .collect();
    let server = std::thread::spawn(move || bodies.iter().for_each(|b| answer_once(&l, b)));
    let d = AprServeDriver {
        base_url,
        model_name: "test".into(),
        _child: std::process::Command::new("sleep").arg("60").spawn().expect("a stand-in child"),
        context_window_size: 4096,
        model_size_bytes: None,
        max_tokens_override: None,
        think: None,
        requested_gpu: true,
        backend_tally: BackendTally::default(),
    };
    for _ in used_gpu {
        let req = make_request(None, vec![crate::agent::driver::Message::User("hi".into())], 8);
        d.complete(req).await.expect("the fake server answers 200");
    }
    server.join().expect("the fake server");
    d.backend_observed()
}

/// #3719: the driver reads `used_gpu` off every 200. Before it, a `--gpu` child
/// that answered from the CPU was a 200 like any other, and the run's document
/// could not say it fell back.
#[tokio::test]
async fn f3719_a_cpu_answer_under_gpu_is_reported_as_a_fallback() {
    let r = observed_after(&[Some(true), Some(false)]).await;
    assert_eq!(
        r,
        Some(BackendReport { requested: "gpu", ran: Some("cpu"), fell_back: Some(true) })
    );
    let r = observed_after(&[Some(true), Some(true)]).await;
    assert_eq!(
        r,
        Some(BackendReport { requested: "gpu", ran: Some("gpu"), fell_back: Some(false) })
    );
}

/// A server that does not say (the pre-#3719 Qwen3.5 route) leaves the run
/// unmeasured: `ran` is null, never a GPU pass.
#[tokio::test]
async fn f3719_an_unreported_answer_is_not_measured() {
    let r = observed_after(&[Some(true), None]).await;
    assert_eq!(r, Some(BackendReport { requested: "gpu", ran: None, fell_back: None }));
}
