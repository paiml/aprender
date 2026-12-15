//! SIMBAKE S4b/S4c: F-15 cross-arch digest receipt & D39 `profile_version = "1"` freeze gate.

/// Digest receipt produced on a single host architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchDigestRecord {
    pub arch: String,
    pub host: String,
    pub scene_sha256: String,
    pub byte_size: u64,
}

/// Freeze readiness proposal combining profile metadata, F-9 error bound, and arch receipts.
#[derive(Debug, Clone, PartialEq)]
pub struct FreezeProposal {
    pub profile_version: String,
    pub f9_max_proj_err: f64,
    pub records: Vec<ArchDigestRecord>,
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// F-15: verify that both `x86_64` and `aarch64` receipts are present and all records
/// carry valid, bit-identical 64-char lowercase hex SHA-256 digests.
pub fn verify_f15_cross_arch(records: &[ArchDigestRecord]) -> Result<String, String> {
    for req in ["x86_64", "aarch64"] {
        if !records.iter().any(|r| r.arch == req) {
            return Err(format!("missing required arch {req}"));
        }
    }
    let mut expected: Option<(&str, &str)> = None;
    for r in records {
        if !is_valid_sha256_hex(&r.scene_sha256) {
            return Err(format!(
                "invalid sha256 digest for arch {}: {}",
                r.arch, r.scene_sha256
            ));
        }
        match expected {
            None => expected = Some((&r.arch, &r.scene_sha256)),
            Some((first_arch, first_digest)) if first_digest != r.scene_sha256 => {
                return Err(format!(
                    "digest mismatch between {first_arch} ({first_digest}) and {} ({})",
                    r.arch, r.scene_sha256
                ));
            }
            _ => {}
        }
    }
    match expected {
        Some((_, digest)) => Ok(digest.to_string()),
        None => Err("missing required arch x86_64".to_string()),
    }
}

/// D39: evaluate freeze readiness (`profile_version == "1"`, finite non-negative `f9_max_proj_err`,
/// and passing F-15 cross-arch digest verification).
pub fn evaluate_freeze_proposal(p: &FreezeProposal) -> Result<(), String> {
    if p.profile_version != "1" {
        return Err(format!(
            "unsupported profile_version {:?}, expected \"1\"",
            p.profile_version
        ));
    }
    if !p.f9_max_proj_err.is_finite() || p.f9_max_proj_err < 0.0 {
        return Err(format!("invalid f9_max_proj_err: {}", p.f9_max_proj_err));
    }
    verify_f15_cross_arch(&p.records).map(|_| ())
}
