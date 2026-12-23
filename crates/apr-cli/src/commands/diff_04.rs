
// ============================================================================
// Tests (Minimal - Most logic is tested in library)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use aprender::format::diff::DiffEntry;
    use std::io::Write;
    use tempfile::{tempdir, NamedTempFile};

    #[test]
    fn a_nan_element_is_never_identical() {
        for bad in [f32::NAN, f32::INFINITY] {
            let stats =
                compute_tensor_diff_stats("w", &[2], &[2], &[1.0, 2.0], &[1.0, bad], false);
            assert_eq!(stats.status, TensorDiffStatus::Critical, "{bad}");
        }
    }
include!("diff_validate_paths.rs");
include!("diff_normalize_tensor_truncate.rs");
include!("diff_print_tensor.rs");
include!("diff_compute_stats_extended.rs");
}
