use pv_grade::{enforce_sandbox_limits, CaseStatus, GradeError, SandboxLimits};

#[test]
fn sandbox_allows_clean_run_at_exact_boundaries() {
    let lim = SandboxLimits {
        wall_timeout_ms: 1000,
        max_output_bytes: 5,
        network_allowed: false,
    };
    let out = enforce_sandbox_limits(1000, 0, "hello", false, &lim).expect("boundary ok");
    assert_eq!(out.status, CaseStatus::Ran);
    assert_eq!(out.exit_code, 0);
    assert_eq!(out.bounded_output, "hello");
    assert!(!out.timed_out && !out.output_capped && !out.network_blocked);
}

#[test]
fn sandbox_enforces_timeout_output_cap_and_network_refusal_with_precedence() {
    let lim = SandboxLimits {
        wall_timeout_ms: 1000,
        max_output_bytes: 4,
        network_allowed: false,
    };

    let net = enforce_sandbox_limits(2000, 0, "abcdef", true, &lim).expect("net");
    assert_eq!(net.status, CaseStatus::NetworkBlocked);
    assert_eq!(net.exit_code, 126);
    assert!(net.network_blocked && net.timed_out && net.output_capped);
    assert_eq!(net.bounded_output, "abcd");

    let to = enforce_sandbox_limits(1001, 0, "abcdef", false, &lim).expect("timeout");
    assert_eq!(to.status, CaseStatus::TimedOut);
    assert_eq!(to.exit_code, 124);
    assert!(to.timed_out && !to.network_blocked);

    let cap = enforce_sandbox_limits(500, 0, "ééé", false, &lim).expect("utf8 cap");
    assert_eq!(cap.status, CaseStatus::OutputCapped);
    assert_eq!(cap.exit_code, 125);
    assert!(cap.output_capped);
    assert_eq!(cap.bounded_output, "éé");
}

#[test]
fn sandbox_rejects_zero_limits_and_permits_network_when_enabled() {
    let z1 = SandboxLimits {
        wall_timeout_ms: 0,
        max_output_bytes: 10,
        network_allowed: false,
    };
    let z2 = SandboxLimits {
        wall_timeout_ms: 10,
        max_output_bytes: 0,
        network_allowed: false,
    };
    assert!(matches!(
        enforce_sandbox_limits(1, 0, "", false, &z1),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        enforce_sandbox_limits(1, 0, "", false, &z2),
        Err(GradeError::Malformed(_))
    ));

    let allow = SandboxLimits {
        wall_timeout_ms: 100,
        max_output_bytes: 10,
        network_allowed: true,
    };
    let out = enforce_sandbox_limits(10, 7, "ok", true, &allow).expect("allow net");
    assert_eq!(out.status, CaseStatus::Ran);
    assert_eq!(out.exit_code, 7);
    assert!(!out.network_blocked);
}
