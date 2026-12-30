use super::*;

#[cfg(unix)]
fn sample_request(id: u64) -> VerifierRequest {
    VerifierRequest {
        id,
        method: "verify".to_string(),
        prompt: "def f (x : Int) : Int := ".to_string(),
        candidate: "x * 2".to_string(),
    }
}

#[cfg(unix)]
fn pid_gone(pid: u32, allow_zombie: bool) -> bool {
    let pid_s = pid.to_string();
    for _ in 0..20 {
        #[cfg(target_os = "linux")]
        {
            match std::fs::read_to_string(format!("/proc/{pid_s}/stat")) {
                Err(_) => return true,
                Ok(stat) if allow_zombie => {
                    if stat
                        .rsplit_once(") ")
                        .map(|(_, rest)| rest.starts_with('Z'))
                        .unwrap_or(false)
                    {
                        return true;
                    }
                }
                Ok(_) => {}
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = allow_zombie;
            if !Command::new("kill")
                .args(["-0", &pid_s])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
            {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    false
}

#[test]
fn falsify_ruchy_bridge_001_parses_and_rejects_bad_rewards() {
    let req = VerifierRequest {
        id: 7,
        method: "verify".to_string(),
        prompt: "def f (x : Int) : Int := ".to_string(),
        candidate: "x + 1".to_string(),
    };
    let encoded = RuchyVerifierBridge::format_request_line(&req).expect("format");
    assert!(encoded.contains("\"id\":7"));

    let good = r#"{"id":7,"ok":true,"reward":0.9,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":2,"obligations_total":2,"sorry_free":true,"rattle_tier":3}"#;
    let parsed = RuchyVerifierBridge::parse_response_line(good).expect("parse good");
    let bridge = RuchyVerifierBridge::new(PathBuf::from("ruchy"));
    assert_eq!(bridge.binary_path(), std::path::Path::new("ruchy"));
    assert!((bridge.verified_reward(&parsed) - 0.90).abs() < 1e-12);

    // Out-of-range reward must fail closed.
    let bad = r#"{"id":7,"ok":true,"reward":1.5,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":2,"obligations_total":2,"sorry_free":true,"rattle_tier":3}"#;
    assert!(RuchyVerifierBridge::parse_response_line(bad).is_err());
}

#[test]
fn falsify_ruchy_bridge_002_blocks_spoofed_shortcut_reward() {
    let bridge = RuchyVerifierBridge::new(PathBuf::from("ruchy")).with_min_hidden_cases(8);
    let spoofed = VerifierResponse {
        id: 1,
        ok: true,
        reward: 1.0,
        parity_4way: true,
        is_non_constant: false, // constant shortcut!
        hidden_passed: 8,
        hidden_total: 8,
        obligations_proved: 2,
        obligations_total: 2,
        sorry_free: true,
        rattle_tier: 4,
        error: None,
    };
    assert_eq!(bridge.verified_reward(&spoofed), 0.0);
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_003_stdio_json_rpc_roundtrip() {
    let bridge = RuchyVerifierBridge::new(PathBuf::from("/bin/sh"));
    let req = sample_request(42);
    let reply = r#"{"id":42,"ok":true,"reward":0.85,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":1,"obligations_total":1,"sorry_free":true,"rattle_tier":0}"#;
    let script = format!("read _line; printf '%s\\n' '{reply}'");
    let resp = bridge.verify_via_stdio(&["-c", &script], &req).expect("stdio roundtrip");
    assert_eq!(resp.id, 42);
    assert!((bridge.verified_reward(&resp) - 0.85).abs() < 1e-12);
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_004_rejects_oversized_response() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_secs(2));
    let req = sample_request(43);
    let script =
        "read _line; dd if=/dev/zero bs=4096 count=20 2>/dev/null | tr '\\0' 'a'; printf '\\n'";
    let err = bridge.verify_via_stdio(&["-c", script], &req).unwrap_err();
    assert!(err.to_string().contains("exceeded"), "unexpected error: {err}");
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_005_times_out_hanging_child() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_millis(150));
    let req = sample_request(44);
    let start = Instant::now();
    let err = bridge.verify_via_stdio(&["-c", "sleep 10"], &req).unwrap_err();
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "timeout took too long: {:?}",
        start.elapsed()
    );
    assert!(err.to_string().contains("timed out"), "unexpected error: {err}");
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_006_closes_stdout_before_wait_no_deadlock() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_secs(2));
    let req = sample_request(45);
    let reply = r#"{"id":45,"ok":true,"reward":0.85,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":1,"obligations_total":1,"sorry_free":true,"rattle_tier":0}"#;
    let script = format!(
        "read _line; printf '%s\\n' '{reply}'; (dd if=/dev/zero bs=4096 count=64 2>/dev/null || true); exit 0"
    );
    let start = Instant::now();
    let resp = bridge.verify_via_stdio(&["-c", &script], &req).expect("no pipe deadlock");
    assert!(start.elapsed() < Duration::from_secs(2), "deadlocked: {:?}", start.elapsed());
    assert_eq!(resp.id, 45);
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_007_reaps_child_on_early_error() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_secs(2));
    let req = sample_request(46);
    let pid_file =
        std::env::temp_dir().join(format!("ruchy_verifier_reap_{}.pid", std::process::id()));
    let _ = std::fs::remove_file(&pid_file);
    let script = format!(
        "echo $$ > '{p}.tmp' && mv '{p}.tmp' '{p}'; dd if=/dev/zero bs=4096 count=20 2>/dev/null | tr '\\0' 'a'; printf '\\n'; sleep 10",
        p = pid_file.display()
    );
    let err = bridge.verify_via_stdio(&["-c", &script], &req).unwrap_err();
    assert!(err.to_string().contains("exceeded"), "unexpected error: {err}");
    let pid_str = std::fs::read_to_string(&pid_file).expect("pid file must be written");
    let _ = std::fs::remove_file(&pid_file);
    let pid: u32 = pid_str.trim().parse().expect("valid numeric child pid");
    assert!(pid_gone(pid, false), "child pid {pid} was not reaped (still alive or zombie)");
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_008_large_request_still_times_out() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_millis(150));
    let mut req = sample_request(47);
    req.candidate = "a".repeat(2 * 1024 * 1024);
    let start = Instant::now();
    let err = bridge.verify_via_stdio(&["-c", "sleep 10"], &req).unwrap_err();
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "large stdin bypassed timeout: {:?}",
        start.elapsed()
    );
    assert!(err.to_string().contains("timed out"), "unexpected error: {err}");
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_009_kills_grandchild_holding_stdout() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_millis(800));
    let req = sample_request(48);
    let pid_file =
        std::env::temp_dir().join(format!("ruchy_verifier_gc_{}.pid", std::process::id()));
    let _ = std::fs::remove_file(&pid_file);
    let script = format!("sleep 10 & echo $! > '{p}'; exit 0", p = pid_file.display());
    let start = Instant::now();
    let err = bridge.verify_via_stdio(&["-c", &script], &req).unwrap_err();
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "grandchild hung reader: {:?}",
        start.elapsed()
    );
    assert!(err.to_string().contains("timed out"), "unexpected error: {err}");
    let pid_str = std::fs::read_to_string(&pid_file).expect("grandchild pid file written");
    let _ = std::fs::remove_file(&pid_file);
    let pid: u32 = pid_str.trim().parse().expect("valid numeric grandchild pid");
    assert!(pid_gone(pid, true), "grandchild pid {pid} survived");
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_010_large_request_reply_or_eof_then_sleep_times_out() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_millis(150));
    let mut req = sample_request(49);
    req.candidate = "a".repeat(2 * 1024 * 1024);
    let reply = r#"{"id":49,"ok":true,"reward":0.85,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":1,"obligations_total":1,"sorry_free":true,"rattle_tier":0}"#;
    for script in [format!("printf '%s\\n' '{reply}'; sleep 10"), "exec >&-; sleep 10".to_string()]
    {
        let start = Instant::now();
        let err = bridge.verify_via_stdio(&["-c", &script], &req).unwrap_err();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "writer.join bypassed timeout on {script}: {:?}",
            start.elapsed()
        );
        assert!(err.to_string().contains("timed out"), "unexpected error: {err}");
    }
}

#[cfg(unix)]
#[test]
fn falsify_ruchy_bridge_011_kills_grandchild_on_normal_exit() {
    let bridge =
        RuchyVerifierBridge::new(PathBuf::from("/bin/sh")).with_timeout(Duration::from_secs(2));
    let req = sample_request(50);
    let pid_file =
        std::env::temp_dir().join(format!("ruchy_verifier_norm_{}.pid", std::process::id()));
    let _ = std::fs::remove_file(&pid_file);
    let reply = r#"{"id":50,"ok":true,"reward":0.85,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":1,"obligations_total":1,"sorry_free":true,"rattle_tier":0}"#;
    let script = format!(
        "read _line; (sleep 10 >/dev/null 2>&1 </dev/null & echo $! > '{p}.tmp' && mv '{p}.tmp' '{p}'); printf '%s\\n' '{reply}'; exit 0",
        p = pid_file.display()
    );
    let resp = bridge.verify_via_stdio(&["-c", &script], &req).expect("normal exit ok");
    assert_eq!(resp.id, 50);
    let pid_str = std::fs::read_to_string(&pid_file).expect("grandchild pid file written");
    let _ = std::fs::remove_file(&pid_file);
    let pid: u32 = pid_str.trim().parse().expect("valid numeric grandchild pid");
    assert!(pid_gone(pid, true), "grandchild {pid} survived normal exit");
}
