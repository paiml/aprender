//! Prose blocks: hash-locked in `docs/readme/README.lock.json`, bounded in words and vocabulary.

use std::collections::BTreeMap;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::Refusal;

pub const LOCK: &str = "docs/readme/README.lock.json";

pub type Lock = BTreeMap<String, String>;

pub fn sha(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The committed lock; none yet is an empty one, an unreadable one is unmeasured.
pub fn load_lock(root: &Path) -> Result<Lock, Refusal> {
    match std::fs::read_to_string(root.join(LOCK)) {
        Ok(t) => serde_json::from_str(&t).map_err(|e| Refusal::unmeasured(format!("{LOCK}: {e}"))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Lock::new()),
        Err(e) => Err(Refusal::unmeasured(format!("{LOCK}: {e}"))),
    }
}

fn is_emoji(c: char) -> bool {
    matches!(c, '\u{1F000}'..='\u{1FAFF}' | '\u{2600}'..='\u{27BF}' | '\u{2B00}'..='\u{2BFF}')
}

/// Every banned thing in one prose block (README-001 §2).
pub fn banned(text: &str) -> Vec<&'static str> {
    let checks: [(&str, &str); 4] = [
        ("superlative `blazing`", r"(?i)\bblazing"),
        ("superlative `world-class`", r"(?i)\bworld[- ]class"),
        (
            "email address",
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}",
        ),
        (
            "roadmap date",
            r"(?i)\bQ[1-4] ?20\d\d\b|\b(coming|lands?|planned|arriv\w+|ships?)\b[^.\n]*\b20\d\d\b",
        ),
    ];
    let mut out: Vec<&'static str> = checks
        .iter()
        .filter(|(_, re)| regex::Regex::new(re).is_ok_and(|r| r.is_match(text)))
        .map(|(name, _)| *name)
        .collect();
    if text.chars().any(is_emoji) {
        out.push("emoji");
    }
    out
}

/// Words of the body, headings excluded.
pub fn words(text: &str) -> usize {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .flat_map(str::split_whitespace)
        .count()
}
