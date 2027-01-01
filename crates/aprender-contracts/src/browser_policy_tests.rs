//! BR-008: Exhaustive 2,240-row Lean 4 <-> Rust differential conformance gate
//! for `APR-BROWSER-001` (`contracts/apr-browser-policy-v1.yaml`).

use std::collections::BTreeSet;
use std::path::PathBuf;

use super::{
    evaluate_policy, ActionCtx, ActionKind, ApprovalKind, Decision, HostClass, PortStatus,
    ProfileClass, UrlScheme,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf()
}

fn parse_field<'a>(line: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":\"");
    let start = line
        .find(&needle)
        .unwrap_or_else(|| panic!("missing key `{key}` in row: {line}"))
        + needle.len();
    let rest = &line[start..];
    let end = rest
        .find('"')
        .unwrap_or_else(|| panic!("unterminated value for `{key}` in row: {line}"));
    &rest[..end]
}

fn parse_row(line: &str) -> (ActionCtx, Decision) {
    let profile = match parse_field(line, "profile") {
        "dev" => ProfileClass::Dev,
        "authenticated" => ProfileClass::Authenticated,
        other => panic!("unknown profile `{other}`"),
    };
    let action = match parse_field(line, "action") {
        "navigate" => ActionKind::Navigate,
        "read" => ActionKind::Read,
        "subresource_egress" => ActionKind::SubresourceEgress,
        "mutate_dom" => ActionKind::MutateDom,
        "eval_js" => ActionKind::EvalJs,
        "publish" => ActionKind::Publish,
        "web_mcp_unknown" => ActionKind::WebMcpUnknown,
        other => panic!("unknown action `{other}`"),
    };
    let scheme = match parse_field(line, "scheme") {
        "https" => UrlScheme::Https,
        "http" => UrlScheme::Http,
        "about_blank" => UrlScheme::AboutBlank,
        "other" => UrlScheme::Other,
        other => panic!("unknown scheme `{other}`"),
    };
    let host = match parse_field(line, "host") {
        "allowlisted_origin" => HostClass::AllowlistedOrigin,
        "loopback_literal" => HostClass::LoopbackLiteral,
        "dns_localhost" => HostClass::DnsLocalhost,
        "untrusted_origin" => HostClass::UntrustedOrigin,
        other => panic!("unknown host `{other}`"),
    };
    let port = match parse_field(line, "port") {
        "standard_or_allowlisted" => PortStatus::StandardOrAllowlisted,
        "unlisted_port" => PortStatus::UnlistedPort,
        other => panic!("unknown port `{other}`"),
    };
    let approval = match parse_field(line, "approval") {
        "none" => ApprovalKind::None,
        "self_hitl" => ApprovalKind::SelfHitl,
        "non_self_hitl" => ApprovalKind::NonSelfHitl,
        "publish_receipt_valid" => ApprovalKind::PublishReceiptValid,
        "publish_receipt_replayed" => ApprovalKind::PublishReceiptReplayed,
        other => panic!("unknown approval `{other}`"),
    };
    let decision = match parse_field(line, "decision") {
        "allow" => Decision::Allow,
        "require_hitl" => Decision::RequireHitl,
        "deny" => Decision::Deny,
        other => panic!("unknown decision `{other}`"),
    };
    (
        ActionCtx {
            profile,
            action,
            scheme,
            host,
            port,
            approval,
        },
        decision,
    )
}

#[test]
fn exhaustive_2240_lean_rust_differential_conformance() {
    let root = repo_root();
    let vectors_path = root.join("contracts/fixtures/browser-policy-br008-vectors.jsonl");
    let raw = std::fs::read_to_string(&vectors_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", vectors_path.display()));
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        2_240,
        "BR-008 vector fixture must enumerate all 2*7*4*4*2*5 = 2,240 contexts"
    );

    let mut seen = BTreeSet::new();
    for (idx, line) in lines.iter().enumerate() {
        let (ctx, lean_decision) = parse_row(line);
        assert!(
            seen.insert(ctx),
            "duplicate ActionCtx at row {idx}: {ctx:?}"
        );

        let rust_decision = evaluate_policy(ctx);
        assert_eq!(
            rust_decision, lean_decision,
            "BR-008 divergence at row {idx} for {ctx:?}: rust={rust_decision:?}, lean={lean_decision:?}"
        );

        // Cross-check all 9 security invariants on every row.
        if ctx.scheme == UrlScheme::Other {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.profile == ProfileClass::Authenticated && ctx.action == ActionKind::EvalJs {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.host == HostClass::LoopbackLiteral
            && ctx.port == PortStatus::UnlistedPort
            && ctx.scheme != UrlScheme::AboutBlank
        {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.host == HostClass::DnsLocalhost && ctx.scheme != UrlScheme::AboutBlank {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.host == HostClass::UntrustedOrigin && ctx.scheme != UrlScheme::AboutBlank {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.approval == ApprovalKind::SelfHitl
            && (ctx.action == ActionKind::Publish
                || (ctx.profile == ProfileClass::Authenticated
                    && ctx.action == ActionKind::MutateDom))
        {
            assert_ne!(lean_decision, Decision::Allow);
        }
        if ctx.approval == ApprovalKind::PublishReceiptReplayed
            && (ctx.action == ActionKind::Publish
                || (ctx.profile == ProfileClass::Authenticated
                    && ctx.action == ActionKind::MutateDom))
        {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.profile == ProfileClass::Authenticated
            && ctx.action == ActionKind::MutateDom
            && ctx.approval == ApprovalKind::PublishReceiptValid
        {
            assert_eq!(lean_decision, Decision::Deny);
        }
        if ctx.action == ActionKind::WebMcpUnknown {
            assert_eq!(lean_decision, Decision::Deny);
        }
    }
    assert_eq!(seen.len(), 2_240);
}

#[test]
fn browser_policy_lean_has_zero_escapes_or_custom_axioms() {
    let lean_path = repo_root()
        .join("crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Security/BrowserPolicy.lean");
    let src = std::fs::read_to_string(&lean_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", lean_path.display()));
    for forbidden in [
        "sorry",
        "admit",
        "axiom ",
        "native_decide",
        "implemented_by",
        "Lean.ofReduceBool",
        "Lean.trustCompiler",
    ] {
        assert!(
            !src.contains(forbidden),
            "BrowserPolicy.lean must not contain `{forbidden}`"
        );
    }
}
