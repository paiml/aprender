//! Unit and adversarial bypass tests for `PV-CODE-001` air-gap policy/probe and `PV-CODE-003`
//! additive sovereign JSON envelope fields.

use super::airgap::{
    parse_proc_net_dev_is_lo_only, parse_proc_net_route_is_empty, probe_tcp_addr_blocked,
};
use super::*;
use crate::agent::code_envelope::{envelope_with_sovereign, SovereignEnvelopeFields};
use crate::agent::result::{AgentLoopResult, TokenUsage};
use std::time::Duration;

const SAMPLE_MODEL_SHA256: &str =
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
const ALT_MODEL_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

fn sample_receipt(prompt: &[u8]) -> PromptReceipt {
    let len = prompt.len() as u64;
    PromptReceipt {
        input_bytes_sent: len,
        input_bytes_consumed: len,
        prompt_sha256: sha256_hex(prompt),
        prompt_tokens: 12,
        completion_tokens: 5,
        actual_model_sha256: SAMPLE_MODEL_SHA256.to_string(),
    }
}

#[test]
fn pv001_airgap_blocks_external_and_telemetry() {
    let modes = [NetworkPolicy::LocalAirGap, NetworkPolicy::ExplicitRemote];
    let endpoints =
        [EndpointKind::LoopbackOnly, EndpointKind::UnixSocket, EndpointKind::ExternalNetwork];

    for mode in modes {
        for endpoint in endpoints {
            assert!(
                !allow_egress(&EgressAttempt { mode, endpoint, telemetry_enabled: true }),
                "telemetry must always be blocked for ({mode:?}, {endpoint:?})"
            );
        }
    }

    assert!(!allow_egress(&EgressAttempt {
        mode: NetworkPolicy::LocalAirGap,
        endpoint: EndpointKind::ExternalNetwork,
        telemetry_enabled: false,
    }));
    assert!(allow_egress(&EgressAttempt {
        mode: NetworkPolicy::LocalAirGap,
        endpoint: EndpointKind::LoopbackOnly,
        telemetry_enabled: false,
    }));
    assert!(allow_egress(&EgressAttempt {
        mode: NetworkPolicy::LocalAirGap,
        endpoint: EndpointKind::UnixSocket,
        telemetry_enabled: false,
    }));
    for endpoint in endpoints {
        assert!(allow_egress(&EgressAttempt {
            mode: NetworkPolicy::ExplicitRemote,
            endpoint,
            telemetry_enabled: false,
        }));
    }
}

#[test]
fn pv001_classify_endpoint_url_is_fail_closed() {
    assert_eq!(classify_endpoint_url("http://127.0.0.1:8080/v1/chat"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("http://127.0.1.1:11434"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("http://localhost:8080/health"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("http://[::1]:8080/v1"), EndpointKind::LoopbackOnly);
    assert_eq!(
        classify_endpoint_url("https://[0:0:0:0:0:0:0:1]:8443/v1"),
        EndpointKind::LoopbackOnly
    );
    assert_eq!(classify_endpoint_url("ws://127.0.0.1:9000/ws"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("unix:///run/apr-serve.sock"), EndpointKind::UnixSocket);
    assert_eq!(classify_endpoint_url("/tmp/apr.sock"), EndpointKind::UnixSocket);

    assert_eq!(classify_endpoint_url("https://api.example.com/v1"), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url("http://192.168.1.5:8080"), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url("http://0.0.0.0:8080"), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url(""), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url("not-a-url"), EndpointKind::ExternalNetwork);
}

#[test]
fn pv001_classify_endpoint_url_blocks_adversarial_bypasses() {
    let bypasses = [
        // Backslash authority confusion (WHATWG vs RFC 3986 differential).
        "http://evil.com\\@localhost",
        "http://evil.com\\@127.0.0.1:8080/v1",
        "http://127.0.0.1\\@evil.com/v1",
        // Userinfo SSRF differentials.
        "http://localhost@evil.example.com/v1",
        "http://user:pass@localhost:8080/v1",
        // Protocol-relative URLs and malformed unix:// URIs.
        "//evil.com/api",
        "///evil.com/api",
        "unix://",
        "unix:////evil.com/api",
        "unix://relative.sock",
        "/",
        // Malformed IPv6 bracket handling and trailing host garbage.
        "http://[::1]evil.com/v1",
        "http://[::1].attacker.com/v1",
        "http://[::1",
        "http://[::1]:99999/v1",
        "http://[::1]:abc/v1",
        "http://[::1]:/v1",
        "http://::1:8080/v1",
        // Disallowed or non-HTTP/WS schemes.
        "file://localhost/etc/passwd",
        "gopher://127.0.0.1:8080/_GET",
        "ftp://localhost/pub",
        // Control characters (including trailing CRLF), embedded whitespace, and malformed ports.
        "http://127.0.0.1:8080\r\n",
        "http://localhost:8080\r\nX-Injected: 1",
        "http://localhost :8080/v1",
        "http://127.0.0.1:8080:9090/v1",
        "http://127.0.0.1:99999/v1",
    ];
    for url in bypasses {
        assert_eq!(
            classify_endpoint_url(url),
            EndpointKind::ExternalNetwork,
            "adversarial URL must fail closed to ExternalNetwork: {url:?}"
        );
    }
}

#[test]
fn pv001_proc_net_parsers_fail_closed() {
    let lo_only = "Inter-|   Receive\n face |bytes\n    lo: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
    assert!(parse_proc_net_dev_is_lo_only(lo_only));

    let with_eth0 = format!("{lo_only}  eth0: 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n");
    assert!(!parse_proc_net_dev_is_lo_only(&with_eth0));
    assert!(!parse_proc_net_dev_is_lo_only(&format!("{lo_only}corrupt_line_no_colon\n")));
    assert!(!parse_proc_net_dev_is_lo_only(""));

    assert!(parse_proc_net_route_is_empty(""));
    assert!(parse_proc_net_route_is_empty("Iface\tDestination\tGateway\tFlags\n"));
    assert!(!parse_proc_net_route_is_empty("Iface0\t00000000\t0101A8C0\t0003\n"));
    assert!(!parse_proc_net_route_is_empty(
        "Iface\tDestination\tGateway\tFlags\nIface0\t00000000\t0101A8C0\t0003\n"
    ));
    assert!(!parse_proc_net_route_is_empty(
        "Iface\tDestination\tGateway\tFlags\neth0\t00000000\t0101A8C0\t0003\n"
    ));
}

#[test]
fn pv001_tcp_probe_fails_closed_when_connect_succeeds() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let err = probe_tcp_addr_blocked(addr, Duration::from_millis(200)).unwrap_err();
    assert_eq!(err.exit_code, EXIT_AIRGAP_BLOCKED);
}

#[test]
fn pv001_live_unshare_net_airgap_probe() {
    let outcome = unshare_net_airgap_probe()
        .expect("unshare_net_airgap_probe must either verify isolation or report unavailable");
    match outcome {
        AirGapProbeOutcome::VerifiedIsolated => {}
        AirGapProbeOutcome::UnshareUnavailable(reason) => {
            assert!(!reason.is_empty(), "unavailable reason must be diagnostic");
        }
    }
}

#[test]
fn pv003_envelope_additive_fields_preserve_schema() {
    let loop_res = AgentLoopResult {
        text: "verified".into(),
        usage: TokenUsage { input_tokens: 100, output_tokens: 25 },
        iterations: 1,
        tool_calls: 0,
    };

    let empty_fields = SovereignEnvelopeFields::default();
    assert!(empty_fields.is_model_hash_consistent());
    let empty_json: serde_json::Value = serde_json::from_str(&envelope_with_sovereign(
        Some(&loop_res),
        None,
        None,
        Duration::from_millis(12),
        Some(&empty_fields),
    ))
    .expect("valid json");
    assert!(empty_json.get("prompt_accounting").is_none());
    assert!(empty_json.get("model_sha256").is_none());
    assert!(empty_json.get("network_policy").is_none());

    let fields = SovereignEnvelopeFields {
        prompt_accounting: Some(sample_receipt(b"hello sovereign")),
        model_sha256: Some(SAMPLE_MODEL_SHA256.to_string()),
        network_policy: Some(NetworkPolicy::LocalAirGap),
    };
    assert!(fields.is_model_hash_consistent());

    let inconsistent = SovereignEnvelopeFields {
        prompt_accounting: Some(sample_receipt(b"hello sovereign")),
        model_sha256: Some(ALT_MODEL_SHA256.to_string()),
        network_policy: Some(NetworkPolicy::LocalAirGap),
    };
    assert!(!inconsistent.is_model_hash_consistent());

    let populated_json: serde_json::Value = serde_json::from_str(&envelope_with_sovereign(
        Some(&loop_res),
        None,
        None,
        Duration::from_millis(12),
        Some(&fields),
    ))
    .expect("valid json");
    assert_eq!(populated_json["status"], "ok");
    assert_eq!(populated_json["model_sha256"], SAMPLE_MODEL_SHA256);
    assert_eq!(populated_json["network_policy"], "local_air_gap");
    assert_eq!(populated_json["prompt_accounting"]["input_bytes_sent"], 15);
    assert_eq!(populated_json["prompt_accounting"]["input_bytes_consumed"], 15);

    let serialized = serde_json::to_string(&fields).expect("serialize");
    let decoded: SovereignEnvelopeFields = serde_json::from_str(&serialized).expect("deserialize");
    assert_eq!(decoded, fields);
}
