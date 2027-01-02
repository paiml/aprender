//! Deterministic browser security policy mirroring `BrowserPolicy.lean`.
//!
//! Zero `allow_loopback_any_port` gap: loopback hosts match IP literals ONLY
//! (`127.0.0.1` / `::1`, never DNS `"localhost"`) and require explicit port allowlisting.
//! `EvalJs` is structurally impossible on `ProfileKind::Authenticated`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use url::{Host, Url};

/// Profile security classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProfileKind {
    /// Ephemeral local development profile (never holds production auth cookies).
    DevEphemeral,
    /// Authenticated profile (`coursera`, `linkedin`, `bluesky`, `trends`).
    Authenticated,
}

/// Normalized URL scheme classification (exhaustive mirror of Lean `Scheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Scheme {
    /// `https://`
    Https,
    /// `http://` (permitted ONLY for explicitly allowlisted IP-literal loopback ports)
    Http,
    /// `about:blank`
    AboutBlank,
    /// Any other scheme (`file:`, `javascript:`, `data:`, `chrome:`, `blob:`, `ftp:`, etc.)
    Other,
}

/// Browser action classification (exhaustive mirror of Lean `ActionKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionKind {
    /// Top-level or frame navigation (`Page.navigate`).
    Navigate,
    /// Sub-resource / redirect / SW / OOPIF network fetch (`Fetch.requestPaused`).
    SubresourceFetch,
    /// Arbitrary JavaScript evaluation (`Runtime.evaluate`).
    EvalJs,
    /// Read-only DOM/A11y inspection.
    ReadDom,
    /// Typing into an input element.
    InputText,
    /// Clicking an element.
    Click,
    /// Uploading a file via `Page.setInputFiles`.
    UploadFile,
    /// Publishing an artifact (requires verified Ed25519 receipt in daemon).
    Publish,
}

/// Operator-maintained WebMCP tool mutation classification.
///
/// Unknown tools ALWAYS default to `Mutating` (fail-closed) — never trust page manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WebMcpToolClass {
    /// Strictly read-only tool approved by operator static map.
    ReadOnly,
    /// Mutating or unknown tool (denied unless explicitly authorized).
    Mutating,
}

/// Exact policy denial reasons (exhaustive mirror of Lean `DenyReason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DenyReason {
    /// Scheme is not permitted (`file:`, `javascript:`, `data:`, `chrome:`, `blob:`, etc.).
    ForbiddenScheme,
    /// `EvalJs` attempted on an authenticated profile.
    EvalForbiddenOnAuthProfile,
    /// Plain `http://` attempted on a non-loopback host.
    InsecureHttpNonLoopback,
    /// Loopback host attempted on a port not in `allowed_loopback_ports`.
    LoopbackPortNotAllowed,
    /// DNS `"localhost"` is rejected (IP literal `127.0.0.1` / `[::1]` required).
    DnsLocalhostForbidden,
    /// Target origin is not in the profile's explicit allowlist.
    OriginNotAllowlisted,
    /// WebMCP tool is mutating or absent from operator static map.
    WebMcpMutatingOrUnknown,
}

impl std::fmt::Display for DenyReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Total decision returned by `BrowserPolicy::evaluate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PolicyDecision {
    /// Action permitted by policy.
    Allow,
    /// Action denied with a specific deterministic reason.
    Deny(DenyReason),
}

/// Total input tuple to `BrowserPolicy::evaluate` (1:1 mirror of Lean `ActionCtx`).
///
/// Fields are private and constructible ONLY from a parsed [`Url`] via
/// [`action_ctx_from_url`] so callers cannot forge `is_dns_localhost = false`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ActionCtx {
    profile: ProfileKind,
    action: ActionKind,
    scheme: Scheme,
    is_ip_loopback: bool,
    is_dns_localhost: bool,
    port: Option<u16>,
    origin: Option<String>,
}

impl ActionCtx {
    /// Profile class (`DevEphemeral` vs `Authenticated`).
    #[must_use]
    pub const fn profile(&self) -> ProfileKind {
        self.profile
    }

    /// Requested action kind.
    #[must_use]
    pub const fn action(&self) -> ActionKind {
        self.action
    }

    /// Normalized URL scheme.
    #[must_use]
    pub const fn scheme(&self) -> Scheme {
        self.scheme
    }

    /// True iff URL host is an IP literal loopback (`127.0.0.1` or `::1`).
    #[must_use]
    pub const fn is_ip_loopback(&self) -> bool {
        self.is_ip_loopback
    }

    /// True iff URL host is the DNS name `"localhost"`.
    #[must_use]
    pub const fn is_dns_localhost(&self) -> bool {
        self.is_dns_localhost
    }

    /// Effective port (explicit or scheme default).
    #[must_use]
    pub const fn port(&self) -> Option<u16> {
        self.port
    }

    /// Canonical lowercase origin (`scheme://host[:port]`) when applicable.
    #[must_use]
    pub fn origin(&self) -> Option<&str> {
        self.origin.as_deref()
    }
}

/// Returns `true` iff `url` has an IP-literal loopback host (`127.0.0.0/8`, `::1`,
/// or IPv4-mapped IPv6 `[::ffff:127.0.0.0/8]`).
///
/// Explicitly returns `false` for DNS `"localhost"` or any domain name.
#[must_use]
pub fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Some(Host::Domain(_)) | None => false,
    }
}

fn is_dns_localhost(host: Option<Host<&str>>) -> bool {
    let Some(Host::Domain(d)) = host else {
        return false;
    };
    let lower = d.strip_suffix('.').unwrap_or(d).to_ascii_lowercase();
    lower == "localhost" || lower.ends_with(".localhost")
}

/// Classify a parsed `Url` into a canonical `ActionCtx`.
#[must_use]
pub fn action_ctx_from_url(profile: ProfileKind, action: ActionKind, url: &Url) -> ActionCtx {
    let scheme = match url.scheme() {
        "https" => Scheme::Https,
        "http" => Scheme::Http,
        "about" if url.as_str() == "about:blank" => Scheme::AboutBlank,
        _ => Scheme::Other,
    };
    let is_ip_loopback = is_loopback_host(url);
    let is_dns_localhost = is_dns_localhost(url.host());
    let port = url.port_or_known_default();
    let origin = match scheme {
        Scheme::Https | Scheme::Http => Some(url.origin().ascii_serialization()),
        Scheme::AboutBlank | Scheme::Other => None,
    };
    ActionCtx {
        profile,
        action,
        scheme,
        is_ip_loopback,
        is_dns_localhost,
        port,
        origin,
    }
}

/// Profile-scoped browser security policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserPolicy {
    /// Allowed canonical origins (`https://www.coursera.org`, `http://127.0.0.1:8080`, etc.).
    pub allowed_origins: BTreeSet<String>,
    /// Explicitly allowed loopback ports (`allow_loopback_any_port` is ALWAYS false).
    pub allowed_loopback_ports: BTreeSet<u16>,
    /// Operator-maintained static WebMCP tool classification map (never loaded from page).
    pub webmcp_tool_classes: BTreeMap<String, WebMcpToolClass>,
}

impl Default for BrowserPolicy {
    fn default() -> Self {
        Self {
            allowed_origins: BTreeSet::new(),
            allowed_loopback_ports: BTreeSet::new(),
            webmcp_tool_classes: BTreeMap::new(),
        }
    }
}

impl BrowserPolicy {
    /// Create a fail-closed empty policy (denies everything except `about:blank` non-eval).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an allowed origin (`scheme://host[:port]`).
    pub fn allow_origin(&mut self, origin: impl Into<String>) -> &mut Self {
        self.allowed_origins.insert(origin.into());
        self
    }

    /// Explicitly allow a single loopback port (never wildcard).
    pub fn allow_loopback_port(&mut self, port: u16) -> &mut Self {
        self.allowed_loopback_ports.insert(port);
        self
    }

    /// Register an operator-approved WebMCP tool class.
    pub fn register_webmcp_tool(
        &mut self,
        name: impl Into<String>,
        class: WebMcpToolClass,
    ) -> &mut Self {
        self.webmcp_tool_classes.insert(name.into(), class);
        self
    }

    /// Evaluate a WebMCP tool call against the operator static map (unknown = mutating = denied).
    #[must_use]
    pub fn evaluate_webmcp_tool(&self, tool_name: &str) -> PolicyDecision {
        match self.webmcp_tool_classes.get(tool_name) {
            Some(WebMcpToolClass::ReadOnly) => PolicyDecision::Allow,
            Some(WebMcpToolClass::Mutating) | None => {
                PolicyDecision::Deny(DenyReason::WebMcpMutatingOrUnknown)
            }
        }
    }

    /// Pure, total, deterministic policy decision function (1:1 mirror of `BrowserPolicy.lean`).
    #[must_use]
    pub fn evaluate(&self, ctx: &ActionCtx) -> PolicyDecision {
        // 1. EvalJs is structurally impossible on authenticated profiles.
        if ctx.action == ActionKind::EvalJs && ctx.profile == ProfileKind::Authenticated {
            return PolicyDecision::Deny(DenyReason::EvalForbiddenOnAuthProfile);
        }

        // 2. Scheme check: Other is unconditionally denied; AboutBlank is safe for non-network ops.
        match ctx.scheme {
            Scheme::Other => return PolicyDecision::Deny(DenyReason::ForbiddenScheme),
            Scheme::AboutBlank => return PolicyDecision::Allow,
            Scheme::Https | Scheme::Http => {}
        }

        // 3. DNS "localhost" is always rejected (prevents DNS rebinding / host confusion).
        if ctx.is_dns_localhost {
            return PolicyDecision::Deny(DenyReason::DnsLocalhostForbidden);
        }

        // 4. Loopback hosts require explicit port allowlist (`allow_loopback_any_port = false`).
        if ctx.is_ip_loopback {
            let Some(port) = ctx.port else {
                return PolicyDecision::Deny(DenyReason::LoopbackPortNotAllowed);
            };
            if !self.allowed_loopback_ports.contains(&port) {
                return PolicyDecision::Deny(DenyReason::LoopbackPortNotAllowed);
            }
        } else if ctx.scheme == Scheme::Http {
            // Plain HTTP is forbidden on all non-loopback hosts.
            return PolicyDecision::Deny(DenyReason::InsecureHttpNonLoopback);
        }

        // 5. Origin allowlist enforcement across Navigate, SubresourceFetch, and all page actions.
        match ctx.origin.as_deref() {
            Some(origin) if self.allowed_origins.contains(origin) => PolicyDecision::Allow,
            _ => PolicyDecision::Deny(DenyReason::OriginNotAllowlisted),
        }
    }

    /// Convenience helper parsing `raw_url` and evaluating against this policy.
    #[must_use]
    pub fn evaluate_url(
        &self,
        profile: ProfileKind,
        action: ActionKind,
        raw_url: &str,
    ) -> PolicyDecision {
        let Ok(parsed) = Url::parse(raw_url) else {
            return PolicyDecision::Deny(DenyReason::ForbiddenScheme);
        };
        let ctx = action_ctx_from_url(profile, action, &parsed);
        self.evaluate(&ctx)
    }

    /// Enumerate a complete finite policy decision matrix for Lean 4 <-> Rust differential testing.
    #[must_use]
    pub fn exhaustive_policy_matrix(&self) -> Vec<(ActionCtx, PolicyDecision)> {
        let profiles = [ProfileKind::DevEphemeral, ProfileKind::Authenticated];
        let actions = [
            ActionKind::Navigate,
            ActionKind::SubresourceFetch,
            ActionKind::EvalJs,
            ActionKind::ReadDom,
            ActionKind::InputText,
            ActionKind::Click,
            ActionKind::UploadFile,
            ActionKind::Publish,
        ];
        let sample_urls = [
            "https://www.coursera.org/learn/rust",
            "https://evil.test/exfil",
            "http://127.0.0.1:8080/health",
            "http://127.0.0.1:9999/unlisted",
            "http://[::1]:8080/v6",
            "http://localhost:8080/dns-bypass",
            "http://www.coursera.org/plain-http",
            "about:blank",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,<script>1</script>",
            "chrome://settings",
        ];

        let mut rows = Vec::with_capacity(profiles.len() * actions.len() * sample_urls.len());
        for profile in profiles {
            for action in actions {
                for raw in sample_urls {
                    if let Ok(parsed) = Url::parse(raw) {
                        let ctx = action_ctx_from_url(profile, action, &parsed);
                        let decision = self.evaluate(&ctx);
                        rows.push((ctx, decision));
                    }
                }
            }
        }
        rows
    }
}
