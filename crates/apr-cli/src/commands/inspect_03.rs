
// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use aprender::format::v2::AprV2Writer;
    use std::io::Write;
    use tempfile::{tempdir, NamedTempFile};

    fn run(p: &Path, v: bool, f: bool, w: bool, j: bool, q: bool) -> Result<(), CliError> {
        let b = crate::invocation_context::MemoryBudget("cpu", u64::MAX, false);
        let (_, tok) = crate::invocation_context::open_local_invocation(p, b, false)?;
        super::run(p, v, f, w, j, q, &tok)
    }
include!("construction.rs");
include!("builder.rs");
}
