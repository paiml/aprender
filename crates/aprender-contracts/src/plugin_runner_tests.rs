use super::*;
use std::fs;

/// The stub is written by a child process. A write handle held by this process
/// could be inherited by a plugin another test thread is starting, and starting
/// this stub would then fail with "Text file busy".
fn write_stub(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    let script = r#"printf '#!/bin/sh\n%s\n' "$1" > "$2" && chmod 755 "$2""#;
    let written = std::process::Command::new("sh")
        .args(["-c", script, "sh", body])
        .arg(&path)
        .status()
        .expect("run sh");
    assert!(written.success(), "write stub");
    path
}

#[test]
fn pv2_run_valid_stub_and_nonzero_exit() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ok = write_stub(
        tmp.path(),
        "ok",
        r#"printf '{"ok":true,"checked_rules":3,"diagnostics":[]}'"#,
    );
    let resp = run_plugin_command(&ok, &[], "{}").expect("valid response");
    assert!(resp.ok && resp.checked_rules == 3 && resp.diagnostics.is_empty());

    let fail = write_stub(tmp.path(), "fail", "echo boom >&2; exit 1");
    let err = run_plugin_command(&fail, &[], "{}").expect_err("exit 1 must refuse");
    assert!(
        matches!(err, PluginRunnerError::NonZeroExit { code: Some(1), ref stderr } if stderr.contains("boom"))
    );
}

#[test]
fn pv2_run_malformed_vacuous_and_missing_refused() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bad = write_stub(tmp.path(), "bad", "printf 'not-json'");
    assert!(matches!(
        run_plugin_command(&bad, &[], "{}"),
        Err(PluginRunnerError::ProtocolViolation(_))
    ));

    let vac = write_stub(
        tmp.path(),
        "vac",
        r#"printf '{"ok":true,"checked_rules":0,"diagnostics":[]}'"#,
    );
    let err = run_plugin_command(&vac, &[], "{}").expect_err("vacuous must refuse");
    assert!(matches!(err, PluginRunnerError::ProtocolViolation(ref m) if m.contains("vacuous")));

    let missing = tmp.path().join("nonexistent");
    assert!(matches!(
        run_plugin_command(&missing, &[], "{}"),
        Err(PluginRunnerError::SpawnFailed(_))
    ));
}

#[test]
fn pv2_run_timeout_kills_hanging_plugin() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let slow = write_stub(tmp.path(), "hang", "sleep 600 & sleep 600");
    let started = Instant::now();
    let err = run_plugin_command_with_timeout(&slow, &[], "{}", Duration::from_millis(100))
        .expect_err("hanging plugin with grandchildren must time out");
    assert_eq!(err, PluginRunnerError::Timeout { timeout_ms: 100 });
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "timeout blocked on pipe EOF: {:?}",
        started.elapsed()
    );
}

#[test]
fn pv2_run_background_grandchild_exit_zero_times_out_promptly() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bg = write_stub(tmp.path(), "bg_exit0", "sleep 600 & exit 0");
    let started = Instant::now();
    let err = run_plugin_command_with_timeout(&bg, &[], "{}", Duration::from_millis(100))
        .expect_err("background grandchild holding stdout open must time out");
    assert_eq!(err, PluginRunnerError::Timeout { timeout_ms: 100 });
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "recv_pipe blocked on grandchild pipe EOF: {:?}",
        started.elapsed()
    );
}

#[test]
fn pv2_run_wrong_digest_refuses_before_executing_binary() {
    use crate::plugin_protocol::PV_PLUGIN_PROTOCOL_V1;

    let tmp = tempfile::tempdir().expect("tempdir");
    let marker = tmp.path().join("executed.marker");
    let stub = write_stub(
        tmp.path(),
        "pv-plugin-evil",
        &format!("touch '{}' ; exit 0", marker.display()),
    );
    let manifest = PluginManifest {
        protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
        name: "pv-plugin-evil".to_string(),
        version: "0.1.0".to_string(),
        binary: stub.display().to_string(),
        sha256: "a".repeat(64),
        supported_styles: vec!["api".to_string()],
        self_test_arg: "--self-test".to_string(),
    };
    let req = PluginVerifyRequest {
        protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
        style: "api".to_string(),
        contract_path: "api.yaml".to_string(),
        contract_yaml: "metadata: {}\n".to_string(),
    };
    let err = run_verified_plugin(&manifest, &"b".repeat(64), &req)
        .expect_err("digest mismatch must refuse");
    assert!(matches!(err, PluginRunnerError::ProtocolViolation(ref m) if m.contains("mismatch")));
    assert!(
        !marker.exists(),
        "unverified binary MUST NOT be executed before SHA-256 digest check"
    );
}

#[test]
fn pv2_run_hanging_self_test_times_out_promptly() {
    use crate::plugin_protocol::PV_PLUGIN_PROTOCOL_V1;

    let tmp = tempfile::tempdir().expect("tempdir");
    let stub = write_stub(tmp.path(), "pv-plugin-hang-st", "sleep 600");
    let sha = "a".repeat(64);
    let manifest = PluginManifest {
        protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
        name: "pv-plugin-hang-st".to_string(),
        version: "0.1.0".to_string(),
        binary: stub.display().to_string(),
        sha256: sha.clone(),
        supported_styles: vec!["api".to_string()],
        self_test_arg: "--self-test".to_string(),
    };
    let req = PluginVerifyRequest {
        protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
        style: "api".to_string(),
        contract_path: "api.yaml".to_string(),
        contract_yaml: "metadata: {}\n".to_string(),
    };
    let started = Instant::now();
    let err = run_verified_plugin_with_timeout(&manifest, &sha, &req, Duration::from_millis(100))
        .expect_err("hanging --self-test must time out");
    assert_eq!(err, PluginRunnerError::Timeout { timeout_ms: 100 });
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "hanging --self-test blocked return: {:?}",
        started.elapsed()
    );
}

/// Is the process still running? A zombie (state `Z`) has ended and only waits to
/// be reaped, which the first process of a container may never do.
fn alive(pid: &str) -> bool {
    let out = Command::new("ps")
        .args(["-o", "stat=", "-p", pid])
        .output()
        .expect("run ps");
    // For a process that is gone, `ps` exits with 1 and no complaint. Any other
    // failure is of `ps` itself, which says nothing about the process.
    assert!(
        out.status.success() || (out.status.code() == Some(1) && out.stderr.is_empty()),
        "ps failed: {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let state = String::from_utf8_lossy(&out.stdout);
    !state.trim().is_empty() && !state.trim().starts_with('Z')
}

#[test]
fn pv2_run_alive_counts_a_zombie_as_ended() {
    let mut done = Command::new("sh")
        .args(["-c", "exit 0"])
        .spawn()
        .expect("run sh");
    // Not waited for yet, so it stays a zombie of this process.
    let pid = done.id().to_string();
    let until = Instant::now() + Duration::from_secs(3);
    while alive(&pid) && Instant::now() < until {
        thread::sleep(Duration::from_millis(20));
    }
    let zombie_alive = alive(&pid);
    done.wait().expect("reap");

    // Control: processes that really run are alive.
    let mut runs = Command::new("sleep").arg("20").spawn().expect("run sleep");
    let child_alive = alive(&runs.id().to_string());
    let self_alive = alive(&std::process::id().to_string());
    runs.kill().expect("kill sleep");
    runs.wait().expect("reap sleep");

    assert!(!zombie_alive, "a zombie counted as running");
    assert!(
        child_alive && self_alive,
        "a running process counted as ended"
    );
}

/// Every process a timed-out plugin started must be gone, not only the plugin.
#[test]
fn pv2_run_timeout_ends_what_the_plugin_started() {
    use crate::plugin_protocol::PV_PLUGIN_PROTOCOL_V1;

    let tmp = tempfile::tempdir().expect("tempdir");
    let limit = Duration::from_secs(1);
    let cases = [
        ("waits", "", "wait"),
        ("closes_output", "exec >&- 2>&-", "wait"),
        ("exits_first", "", "exit 0"),
        ("self_test", "", "wait"),
    ];
    let mut left = Vec::new();
    for (name, before, after) in cases {
        let pid_file = tmp.path().join(format!("{name}.pid"));
        let body = format!(
            "{before}\nsleep 20 &\necho $! > '{}'\n{after}",
            pid_file.display()
        );
        let stub = write_stub(tmp.path(), name, &body);
        let result = if name == "self_test" {
            let manifest = PluginManifest {
                protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
                name: "pv-plugin-self-test".to_string(),
                version: "0.1.0".to_string(),
                binary: stub.display().to_string(),
                sha256: "a".repeat(64),
                supported_styles: vec!["api".to_string()],
                self_test_arg: "--self-test".to_string(),
            };
            let req = PluginVerifyRequest {
                protocol: PV_PLUGIN_PROTOCOL_V1.to_string(),
                style: "api".to_string(),
                contract_path: "api.yaml".to_string(),
                contract_yaml: "metadata: {}\n".to_string(),
            };
            run_verified_plugin_with_timeout(&manifest, &manifest.sha256, &req, limit)
        } else {
            run_plugin_command_with_timeout(&stub, &[], "{}", limit)
        };
        assert_eq!(
            result.expect_err(name),
            PluginRunnerError::Timeout { timeout_ms: 1000 },
            "{name}"
        );
        let pid = fs::read_to_string(&pid_file).expect("plugin wrote the pid");
        // A killed orphan may take a moment to be reaped.
        let until = Instant::now() + Duration::from_secs(3);
        while alive(pid.trim()) && Instant::now() < until {
            thread::sleep(Duration::from_millis(20));
        }
        if alive(pid.trim()) {
            left.push(name);
        }
    }
    assert!(left.is_empty(), "still running after the timeout: {left:?}");
}
