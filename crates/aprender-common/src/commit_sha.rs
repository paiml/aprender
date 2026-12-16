//! Strictly validated 40-character lowercase hexadecimal Git commit SHA (#6570 I-06).

use std::fmt;
use std::str::FromStr;

/// Error returned when parsing a [`CommitSha`] from a non-40-hex or uppercase string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidCommitSha {
    pub raw: String,
    pub reason: &'static str,
}

impl fmt::Display for InvalidCommitSha {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid commit SHA `{}`: {}", self.raw, self.reason)
    }
}

impl std::error::Error for InvalidCommitSha {}

/// Immutable 40-character lowercase hexadecimal Git commit SHA.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CommitSha(String);

impl CommitSha {
    /// Parse a strict 40-character lowercase ASCII hexadecimal commit SHA.
    pub fn parse(raw: &str) -> Result<Self, InvalidCommitSha> {
        if raw.len() != 40 {
            return Err(InvalidCommitSha {
                raw: raw.to_string(),
                reason: "expected exactly 40 lowercase hex characters",
            });
        }
        if !raw.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(InvalidCommitSha {
                raw: raw.to_string(),
                reason: "must contain only lowercase hex digits [0-9a-f]",
            });
        }
        Ok(Self(raw.to_string()))
    }

    /// Borrow the validated 40-character lowercase hex string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for CommitSha {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CommitSha {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for CommitSha {
    type Err = InvalidCommitSha;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<&str> for CommitSha {
    type Error = InvalidCommitSha;
    fn try_from(s: &str) -> Result<Self, Self::Error> {
        Self::parse(s)
    }
}

impl TryFrom<String> for CommitSha {
    type Error = InvalidCommitSha;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        Self::parse(&s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_sha_accepts_40_lowercase_hex_and_rejects_all_invalid_forms() {
        let valid = "abcdef0123456789abcdef0123456789abcdef01";
        let sha = CommitSha::parse(valid).expect("valid 40-hex");
        assert_eq!(sha.as_str(), valid);
        assert_eq!(sha.to_string(), valid);

        for bad in [
            "",
            "unknown",
            "b51234a",
            &"a".repeat(39),
            &"a".repeat(41),
            &"A".repeat(40),
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            "abcdef0123456789abcdef0123456789abcdef0g",
        ] {
            assert!(
                CommitSha::parse(bad).is_err(),
                "expected refusal for non-40-lowercase-hex: {bad}"
            );
        }
    }
}
