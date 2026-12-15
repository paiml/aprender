//! PVG-S4b: Offline sandbox limit enforcement (wall timeout, output size cap, network refusal).

use crate::{CaseStatus, GradeError};

/// Deterministic offline sandbox limits enforced on every runner invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxLimits {
    /// Maximum wall-clock duration in milliseconds (must be > 0).
    pub wall_timeout_ms: u64,
    /// Maximum captured output bytes before truncation (must be > 0).
    pub max_output_bytes: usize,
    /// Whether outbound network I/O is permitted (false for offline grading).
    pub network_allowed: bool,
}

impl Default for SandboxLimits {
    fn default() -> Self {
        Self {
            wall_timeout_ms: 30_000,
            max_output_bytes: 65_536,
            network_allowed: false,
        }
    }
}

impl SandboxLimits {
    /// Validate that all numeric limits are strictly positive.
    pub fn validate(&self) -> Result<(), GradeError> {
        if self.wall_timeout_ms == 0 || self.max_output_bytes == 0 {
            return Err(GradeError::Malformed(
                "sandbox wall_timeout_ms and max_output_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Observed post-enforcement sandbox facts for a single execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxOutcome {
    pub status: CaseStatus,
    pub exit_code: i32,
    pub bounded_output: String,
    pub timed_out: bool,
    pub output_capped: bool,
    pub network_blocked: bool,
}

/// Enforce offline sandbox limits on a raw execution observation.
///
/// Precedence (fail-closed): network attempt (when disallowed) > wall timeout > output cap > raw exit.
pub fn enforce_sandbox_limits(
    elapsed_ms: u64,
    raw_exit_code: i32,
    raw_output: &str,
    network_attempted: bool,
    limits: &SandboxLimits,
) -> Result<SandboxOutcome, GradeError> {
    limits.validate()?;
    let network_blocked = network_attempted && !limits.network_allowed;
    let timed_out = elapsed_ms > limits.wall_timeout_ms;
    let (bounded_output, output_capped) = truncate_utf8(raw_output, limits.max_output_bytes);

    let (status, exit_code) = if network_blocked {
        (CaseStatus::NetworkBlocked, 126)
    } else if timed_out {
        (CaseStatus::TimedOut, 124)
    } else if output_capped {
        (CaseStatus::OutputCapped, 125)
    } else {
        (CaseStatus::Ran, raw_exit_code)
    };

    Ok(SandboxOutcome {
        status,
        exit_code,
        bounded_output,
        timed_out,
        output_capped,
        network_blocked,
    })
}

fn truncate_utf8(s: &str, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes {
        return (s.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_owned(), true)
}
