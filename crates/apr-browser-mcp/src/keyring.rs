//! Origin-keyed zero-plaintext credential keyring (`APR-BROWSER-001`).
//!
//! Secrets are resolved ONLY for an exact canonical origin match and are NEVER
//! returned in MCP tool responses (callers receive `{ typed_chars }` only).

use crate::McpBrowserError;
use std::collections::BTreeMap;

/// Abstract OS-keyring / secret store keyed strictly by `(canonical_origin, key_name)`.
pub trait CredentialStore {
    /// Resolve a credential secret strictly bound to `canonical_origin`.
    fn resolve_for_origin(
        &self,
        canonical_origin: &str,
        key_name: &str,
    ) -> Result<String, McpBrowserError>;
}

/// In-memory / test-injectable origin-keyed credential store.
#[derive(Debug, Default, Clone)]
pub struct OriginKeyedKeyring {
    entries: BTreeMap<(String, String), String>,
}

impl OriginKeyedKeyring {
    /// Create an empty origin-keyed keyring.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind `secret` strictly to `(canonical_origin, key_name)`.
    pub fn insert(
        &mut self,
        canonical_origin: impl Into<String>,
        key_name: impl Into<String>,
        secret: impl Into<String>,
    ) {
        self.entries
            .insert((canonical_origin.into(), key_name.into()), secret.into());
    }
}

impl CredentialStore for OriginKeyedKeyring {
    fn resolve_for_origin(
        &self,
        canonical_origin: &str,
        key_name: &str,
    ) -> Result<String, McpBrowserError> {
        self.entries
            .get(&(canonical_origin.to_string(), key_name.to_string()))
            .cloned()
            .ok_or_else(|| McpBrowserError::CredentialOriginMismatch {
                origin: canonical_origin.to_string(),
                key: key_name.to_string(),
            })
    }
}
