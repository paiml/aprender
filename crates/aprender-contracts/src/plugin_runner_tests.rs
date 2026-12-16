use super::*;
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn write_stub(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write stub");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod stub");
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
