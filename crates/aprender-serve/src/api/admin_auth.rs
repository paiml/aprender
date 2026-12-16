//! Admin endpoint Bearer authentication & loopback bind guard (`#8662` PR 15, `F-HTTP-002`/`F-HTTP-004`).

use std::net::IpAddr;

/// Policy governing access to administrative training & file routes.
#[derive(Clone, PartialEq, Eq)]
pub struct AdminAuthPolicy {
    /// Whether administrative endpoints are enabled.
    pub enable_admin: bool,
    bearer_token: Option<String>,
}

impl std::fmt::Debug for AdminAuthPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdminAuthPolicy")
            .field("enable_admin", &self.enable_admin)
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

impl AdminAuthPolicy {
    /// Creates a loopback-only default policy (admin disabled, no token).
    #[must_use]
    pub const fn loopback_default() -> Self {
        Self {
            enable_admin: false,
            bearer_token: None,
        }
    }

    /// Creates an enabled admin policy requiring a non-empty Bearer token (`>= 16` ASCII bytes).
    pub fn with_bearer_token(token: impl Into<String>) -> Result<Self, String> {
        let tok = token.into();
        if tok.len() < 16 || tok.bytes().any(|b| !b.is_ascii_graphic()) {
            return Err("admin bearer token must be >= 16 printable ASCII bytes".into());
        }
        Ok(Self {
            enable_admin: true,
            bearer_token: Some(tok),
        })
    }

    /// Refuses non-loopback bind addresses unless `--enable-admin` with a Bearer token is active.
    pub fn check_bind_addr(&self, ip: IpAddr) -> Result<(), String> {
        if ip.is_loopback() {
            return Ok(());
        }
        if !self.enable_admin || self.bearer_token.is_none() {
            return Err(format!(
                "refusing non-loopback admin bind on {ip} without --enable-admin and bearer token"
            ));
        }
        Ok(())
    }

    /// Authorizes an incoming HTTP `Authorization` header using constant-time byte comparison.
    pub fn authorize(&self, auth_header: Option<&str>) -> Result<(), &'static str> {
        if !self.enable_admin {
            return Err("admin routes disabled");
        }
        let expected = self
            .bearer_token
            .as_deref()
            .ok_or("missing configured admin token")?;
        let raw = auth_header.ok_or("missing Authorization header")?;
        let candidate = raw
            .strip_prefix("Bearer ")
            .ok_or("Authorization header must use Bearer scheme")?;
        if constant_time_eq(expected.as_bytes(), candidate.as_bytes()) {
            Ok(())
        } else {
            Err("invalid bearer token")
        }
    }
}

/// Constant-time equality over byte slices (does not short-circuit on mismatch).
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut acc = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        acc |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    acc == 0
}
