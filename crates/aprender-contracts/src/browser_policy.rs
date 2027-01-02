//! APR-BROWSER-001 browser security policy decision kernel (`contracts/apr-browser-policy-v1.yaml`).
//!
//! Mirrors `ProvableContracts.Theorems.Security.BrowserPolicy.evaluate` 1:1 over the exact
//! 2,240-element discrete `ActionCtx` domain (zero `allow_loopback_any_port` gap, verified
//! exhaustively by `BR-008` in `src/browser_policy_tests.rs`).

/// Browser profile isolation class (`dev` ephemeral vs authenticated service-UID profile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileClass {
    Dev,
    Authenticated,
}

/// Browser tool or egress action kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActionKind {
    Navigate,
    Read,
    SubresourceEgress,
    MutateDom,
    EvalJs,
    Publish,
    WebMcpUnknown,
}

/// Parsed URL scheme class (`Other` covers `file:`, `javascript:`, `data:`, `chrome:`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UrlScheme {
    Https,
    Http,
    AboutBlank,
    Other,
}

/// Parsed host classification (`LoopbackLiteral` is strictly IPv4 `127.0.0.1` / IPv6 `::1`, never DNS `"localhost"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostClass {
    AllowlistedOrigin,
    LoopbackLiteral,
    DnsLocalhost,
    UntrustedOrigin,
}

/// Port allowlist status (`allow_loopback_any_port = false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PortStatus {
    StandardOrAllowlisted,
    UnlistedPort,
}

/// Approval / receipt evidence attached to an action envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ApprovalKind {
    None,
    SelfHitl,
    NonSelfHitl,
    PublishReceiptValid,
    PublishReceiptReplayed,
}

/// Total, fail-closed policy decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Decision {
    Allow,
    RequireHitl,
    Deny,
}

/// Complete discrete input context to [`evaluate_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionCtx {
    pub profile: ProfileClass,
    pub action: ActionKind,
    pub scheme: UrlScheme,
    pub host: HostClass,
    pub port: PortStatus,
    pub approval: ApprovalKind,
}

/// Origin egress predicate matching `BrowserPolicy.originAllowed`.
#[must_use]
pub const fn origin_allowed(scheme: UrlScheme, host: HostClass, port: PortStatus) -> bool {
    matches!(
        (scheme, host, port),
        (
            UrlScheme::Https,
            HostClass::AllowlistedOrigin,
            PortStatus::StandardOrAllowlisted
        ) | (
            UrlScheme::Http | UrlScheme::Https,
            HostClass::LoopbackLiteral,
            PortStatus::StandardOrAllowlisted
        )
    )
}

const fn evaluate_about_blank(profile: ProfileClass, action: ActionKind) -> Decision {
    match action {
        ActionKind::Read | ActionKind::Navigate => Decision::Allow,
        ActionKind::EvalJs => match profile {
            ProfileClass::Dev => Decision::Allow,
            ProfileClass::Authenticated => Decision::Deny,
        },
        ActionKind::WebMcpUnknown
        | ActionKind::SubresourceEgress
        | ActionKind::MutateDom
        | ActionKind::Publish => Decision::Deny,
    }
}

const fn evaluate_mutate_dom(profile: ProfileClass, approval: ApprovalKind) -> Decision {
    match profile {
        ProfileClass::Dev => Decision::Allow,
        ProfileClass::Authenticated => match approval {
            ApprovalKind::NonSelfHitl => Decision::Allow,
            ApprovalKind::PublishReceiptValid | ApprovalKind::PublishReceiptReplayed => {
                Decision::Deny
            }
            ApprovalKind::None | ApprovalKind::SelfHitl => Decision::RequireHitl,
        },
    }
}

const fn evaluate_publish(approval: ApprovalKind) -> Decision {
    match approval {
        ApprovalKind::PublishReceiptReplayed => Decision::Deny,
        ApprovalKind::PublishReceiptValid | ApprovalKind::NonSelfHitl => Decision::Allow,
        ApprovalKind::None | ApprovalKind::SelfHitl => Decision::RequireHitl,
    }
}

const fn evaluate_http_action(ctx: ActionCtx) -> Decision {
    if !origin_allowed(ctx.scheme, ctx.host, ctx.port) {
        return Decision::Deny;
    }
    match ctx.action {
        ActionKind::WebMcpUnknown => Decision::Deny,
        ActionKind::EvalJs => match ctx.profile {
            ProfileClass::Dev => Decision::Allow,
            ProfileClass::Authenticated => Decision::Deny,
        },
        ActionKind::Read | ActionKind::Navigate | ActionKind::SubresourceEgress => Decision::Allow,
        ActionKind::MutateDom => evaluate_mutate_dom(ctx.profile, ctx.approval),
        ActionKind::Publish => evaluate_publish(ctx.approval),
    }
}

/// Total, deterministic, fail-closed policy decision kernel matching `BrowserPolicy.evaluate`.
#[must_use]
pub const fn evaluate_policy(ctx: ActionCtx) -> Decision {
    match ctx.scheme {
        UrlScheme::Other => Decision::Deny,
        UrlScheme::AboutBlank => evaluate_about_blank(ctx.profile, ctx.action),
        UrlScheme::Https | UrlScheme::Http => evaluate_http_action(ctx),
    }
}

#[cfg(test)]
#[path = "browser_policy_tests.rs"]
mod tests;
