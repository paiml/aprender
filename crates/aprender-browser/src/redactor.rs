//! Single canonical secret redactor & untrusted-data nonce barrier (`BR-004`).
//!
//! Applied uniformly to console lines, URL query AND fragment (`#access_token=...`),
//! `postData`, WebSocket frames, `Log.entryAdded`, `Page.javascriptDialogOpening.message`,
//! normalized sensitive header classes, password inputs, and per-tab dynamic secrets.

use crate::BrowserError;
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use url::Url;

const REDACTED: &str = "[REDACTED]";

const SENSITIVE_HEADER_SUBSTRINGS: &[&str] =
    &["auth", "cookie", "key", "token", "secret", "session"];

const SENSITIVE_PARAM_KEYS: &[&str] = &[
    "access_token",
    "id_token",
    "refresh_token",
    "token",
    "api_key",
    "apikey",
    "key",
    "secret",
    "password",
    "passwd",
    "session",
    "session_id",
    "auth",
    "code",
];

/// Redacted HTTP header pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactedHeader {
    /// Original header name.
    pub name: String,
    /// Redacted or preserved header value.
    pub value: String,
}

/// Canonical secret redactor with per-tab dynamic secret scrubbing and nonce tracking.
#[derive(Debug, Clone)]
pub struct CanonicalRedactor {
    patterns: Vec<Regex>,
    dynamic_secrets: BTreeSet<String>,
    issued_nonces: BTreeSet<String>,
}

impl Default for CanonicalRedactor {
    fn default() -> Self {
        Self::new()
    }
}

impl CanonicalRedactor {
    /// Build the canonical redactor with compiled secret patterns.
    ///
    /// # Panics
    /// Never panics: all static regex literals are compile-time validated by unit tests.
    #[must_use]
    pub fn new() -> Self {
        let raw_patterns = [
            // Bearer / Basic Authorization tokens
            r"(?i)(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}",
            // JWTs (three base64url segments)
            r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
            // Common API key prefixes (OpenAI/Anthropic/GitHub/HF/Google/AWS)
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b",
            // Key-value assignments in postData / console / fragments / WS payloads
            r#"(?i)\b(access_token|id_token|refresh_token|api_key|apikey|password|passwd|secret|session_id|token)\s*[:=]\s*[^\s&;,"']+"#,
        ];
        let patterns = raw_patterns
            .iter()
            .filter_map(|p| Regex::new(p).ok())
            .collect();
        Self {
            patterns,
            dynamic_secrets: BTreeSet::new(),
            issued_nonces: BTreeSet::new(),
        }
    }

    /// Register a credential secret injected into a tab so any subsequent echo is scrubbed.
    pub fn register_tab_secret(&mut self, secret: &str) {
        if secret.len() >= 4 {
            self.dynamic_secrets.insert(secret.to_string());
        }
    }

    /// Scrub arbitrary text (console line, `postData`, WebSocket frame, `Log.entryAdded`,
    /// or `Page.javascriptDialogOpening.message`).
    #[must_use]
    pub fn redact_text(&self, input: &str) -> String {
        let mut out = input.to_string();
        for secret in &self.dynamic_secrets {
            if out.contains(secret.as_str()) {
                out = out.replace(secret.as_str(), REDACTED);
            }
        }
        for re in &self.patterns {
            out = re.replace_all(&out, REDACTED).into_owned();
        }
        out
    }

    /// Scrub sensitive parameters from BOTH URL query AND URL fragment (`#access_token=...`).
    #[must_use]
    pub fn redact_url(&self, raw_url: &str) -> String {
        let Ok(mut parsed) = Url::parse(raw_url) else {
            return self.redact_text(raw_url);
        };
        if !parsed.username().is_empty() || parsed.password().is_some() {
            let _ = parsed.set_username(REDACTED);
            let _ = parsed.set_password(Some(REDACTED));
        }
        if let Some(query) = parsed.query() {
            let scrubbed = scrub_kv_pairs(query, self);
            parsed.set_query(Some(&scrubbed));
        }
        if let Some(fragment) = parsed.fragment() {
            let scrubbed = scrub_kv_pairs(fragment, self);
            parsed.set_fragment(Some(&scrubbed));
        }
        self.redact_text(parsed.as_str())
    }

    /// Scrub normalized header classes (`*auth*`, `*cookie*`, `*key*`, `*token*`, `*secret*`, `*session*`).
    #[must_use]
    pub fn redact_header(&self, name: &str, value: &str) -> RedactedHeader {
        let lower = name.to_ascii_lowercase();
        let is_sensitive = SENSITIVE_HEADER_SUBSTRINGS
            .iter()
            .any(|needle| lower.contains(needle));
        let scrubbed = if is_sensitive {
            REDACTED.to_string()
        } else {
            self.redact_text(value)
        };
        RedactedHeader {
            name: name.to_string(),
            value: scrubbed,
        }
    }

    /// Never serialize `value` for `input_type=password`.
    #[must_use]
    pub fn redact_input_value(&self, input_type: &str, value: &str) -> String {
        if input_type.eq_ignore_ascii_case("password") {
            REDACTED.to_string()
        } else {
            self.redact_text(value)
        }
    }

    /// Wrap untrusted page text in a per-response cryptographic nonce delimiter.
    pub fn wrap_untrusted(&mut self, payload: &str, seed_counter: u64) -> (String, String) {
        let mut hasher = Sha256::new();
        hasher.update(b"apr-browser-untrusted-nonce-v1:");
        hasher.update(seed_counter.to_le_bytes());
        hasher.update(payload.as_bytes());
        let digest = hasher.finalize();
        let mut nonce = String::with_capacity(24);
        for byte in &digest[..12] {
            use std::fmt::Write as _;
            let _ = write!(nonce, "{byte:02x}");
        }
        self.issued_nonces.insert(nonce.clone());
        let safe_payload = self.redact_text(payload);
        let wrapped = format!(
            "<untrusted_browser_data nonce=\"{nonce}\">\n{safe_payload}\n</untrusted_browser_data>"
        );
        (nonce, wrapped)
    }

    /// Refuse any outbound `browser_type`/`browser_goto` argument echoing an issued untrusted nonce.
    pub fn reject_untrusted_echo(&self, outbound_text: &str) -> Result<(), BrowserError> {
        if outbound_text.contains("<untrusted_browser_data")
            || outbound_text.contains("</untrusted_browser_data>")
        {
            return Err(BrowserError::UntrustedEcho);
        }
        for nonce in &self.issued_nonces {
            if outbound_text.contains(nonce.as_str()) {
                return Err(BrowserError::UntrustedEcho);
            }
        }
        Ok(())
    }
}

fn scrub_kv_pairs(segment: &str, redactor: &CanonicalRedactor) -> String {
    segment
        .split('&')
        .map(|part| {
            if let Some((k, v)) = part.split_once('=') {
                let kl = k.to_ascii_lowercase();
                let key_sensitive = SENSITIVE_PARAM_KEYS
                    .iter()
                    .any(|s| kl == *s || kl.contains(s));
                if key_sensitive {
                    format!("{k}={REDACTED}")
                } else {
                    format!("{k}={}", redactor.redact_text(v))
                }
            } else {
                redactor.redact_text(part)
            }
        })
        .collect::<Vec<_>>()
        .join("&")
}
