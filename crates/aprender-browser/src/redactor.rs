//! Single canonical secret redactor & untrusted-data nonce barrier (`BR-004`).
//!
//! Applied uniformly to console lines, URL query AND fragment (`#access_token=...`),
//! `postData`, WebSocket frames, `Log.entryAdded`, `Page.javascriptDialogOpening.message`,
//! normalized sensitive header classes, password inputs, and per-tab dynamic secrets.

use crate::BrowserError;
use regex::Regex;
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use url::Url;

const REDACTED: &str = "[REDACTED]";
const MAX_ISSUED_NONCES: usize = 1024;
const UNTRUSTED_TAG_ESCAPE_PATTERN: &str = r"(?i)</?untrusted_browser_data\b[^>]*>";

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

/// Canonical secret redactor with per-tab dynamic secret scrubbing and bounded CSPRNG nonce tracking.
#[derive(Clone)]
pub struct CanonicalRedactor {
    patterns: Vec<Regex>,
    untrusted_tag_re: Regex,
    dynamic_secrets: BTreeSet<(Reverse<usize>, String)>,
    issued_nonces: VecDeque<String>,
    session_secret: [u8; 32],
}

impl fmt::Debug for CanonicalRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanonicalRedactor")
            .field("patterns_len", &self.patterns.len())
            .field("dynamic_secrets_len", &self.dynamic_secrets.len())
            .field("issued_nonces_len", &self.issued_nonces.len())
            .field("session_secret", &REDACTED)
            .finish()
    }
}

fn generate_session_secret() -> [u8; 32] {
    let mut secret = [0u8; 32];
    #[cfg(unix)]
    {
        use std::io::Read as _;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            if f.read_exact(&mut secret).is_ok() {
                return secret;
            }
        }
    }
    let mut hasher = Sha256::new();
    for i in 0u64..4 {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher as _, Hasher as _};
        let mut h = RandomState::new().build_hasher();
        h.write_u64(i);
        hasher.update(h.finish().to_le_bytes());
    }
    hasher.update(std::process::id().to_le_bytes());
    let digest = hasher.finalize();
    secret.copy_from_slice(&digest[..32]);
    secret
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
    /// Panics fail-closed if any static redactor regex fails to compile (compile-time validated).
    #[must_use]
    pub fn new() -> Self {
        let raw_patterns = [
            // Bearer / Basic Authorization tokens
            r"(?i)(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}",
            // JWTs (three base64url segments)
            r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
            // Common API key prefixes (OpenAI/Anthropic/GitHub/HF/Google/AWS)
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b",
            // Key-value assignments in JSON, postData, console, fragments, and WS payloads
            // (matches unquoted, single-quoted, double-quoted values and JSON key-value pairs)
            r#"(?i)(?:["']?\b(?:access_token|id_token|refresh_token|api_key|apikey|password|passwd|secret|session_id|token)\b["']?)\s*[:=]\s*(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s&;,"'}]+)"#,
        ];
        let patterns = raw_patterns
            .iter()
            .map(|p| Regex::new(p).expect("static canonical redactor regex must compile"))
            .collect();
        let untrusted_tag_re = Regex::new(UNTRUSTED_TAG_ESCAPE_PATTERN)
            .expect("static untrusted_browser_data tag regex must compile");
        Self {
            patterns,
            untrusted_tag_re,
            dynamic_secrets: BTreeSet::new(),
            issued_nonces: VecDeque::with_capacity(64),
            session_secret: generate_session_secret(),
        }
    }

    /// Register a credential secret injected into a tab so any subsequent echo is scrubbed.
    ///
    /// Fails closed if `secret` is shorter than 4 characters.
    pub fn register_tab_secret(&mut self, secret: &str) -> Result<(), BrowserError> {
        if secret.len() < 4 {
            return Err(BrowserError::InvalidSecret(
                "tab secret must be at least 4 characters".to_string(),
            ));
        }
        self.dynamic_secrets
            .insert((Reverse(secret.len()), secret.to_string()));
        Ok(())
    }

    /// Scrub arbitrary text (console line, `postData`, WebSocket frame, `Log.entryAdded`,
    /// or `Page.javascriptDialogOpening.message`).
    #[must_use]
    pub fn redact_text(&self, input: &str) -> String {
        let mut out = input.to_string();
        // Iterate longest-first (Reverse<usize>) so prefix secrets cannot leak suffixes.
        for (_, secret) in &self.dynamic_secrets {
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

    /// Wrap untrusted page text in a per-response CSPRNG-mixed nonce delimiter,
    /// escaping any literal `<untrusted_browser_data` / `</untrusted_browser_data>` tags.
    pub fn wrap_untrusted(&mut self, payload: &str, seed_counter: u64) -> (String, String) {
        let mut hasher = Sha256::new();
        hasher.update(b"apr-browser-untrusted-nonce-v2:");
        hasher.update(self.session_secret);
        hasher.update(seed_counter.to_le_bytes());
        hasher.update(payload.as_bytes());
        let digest = hasher.finalize();
        let mut nonce = String::with_capacity(24);
        for byte in &digest[..12] {
            use std::fmt::Write as _;
            let _ = write!(nonce, "{byte:02x}");
        }
        if self.issued_nonces.len() >= MAX_ISSUED_NONCES {
            self.issued_nonces.pop_front();
        }
        self.issued_nonces.push_back(nonce.clone());
        let redacted = self.redact_text(payload);
        let safe_payload = self
            .untrusted_tag_re
            .replace_all(&redacted, "[ESCAPED_UNTRUSTED_TAG]")
            .into_owned();
        let wrapped = format!(
            "<untrusted_browser_data nonce=\"{nonce}\">\n{safe_payload}\n</untrusted_browser_data>"
        );
        (nonce, wrapped)
    }

    /// Refuse any outbound `browser_type`/`browser_goto` argument echoing an issued untrusted nonce
    /// or literal untrusted-data delimiter tag (case-insensitive).
    pub fn reject_untrusted_echo(&self, outbound_text: &str) -> Result<(), BrowserError> {
        let lower = outbound_text.to_ascii_lowercase();
        if lower.contains("<untrusted_browser_data") || lower.contains("</untrusted_browser_data") {
            return Err(BrowserError::UntrustedEcho);
        }
        for nonce in &self.issued_nonces {
            if lower.contains(nonce.as_str()) {
                return Err(BrowserError::UntrustedEcho);
            }
        }
        Ok(())
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn scrub_kv_pairs(segment: &str, redactor: &CanonicalRedactor) -> String {
    segment
        .split('&')
        .map(|part| {
            if let Some((k, v)) = part.split_once('=') {
                let kl = percent_decode(k).to_ascii_lowercase();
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
