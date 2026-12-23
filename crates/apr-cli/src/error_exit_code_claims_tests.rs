//! Claim 86 falsification tests for `CliError::exit_code_value`
//! (`crates/apr-cli/src/error.rs`).
//!
//! Exhaustively witnesses all 19 variants of `CliError` against
//! `ProvableContracts.Claims.cli_exit_code_semantics` and
//! `ProvableContracts.Claims.cli_exit_code_eq_iff_same_class`.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;

use super::{CliError, ConstraintRefusal};

/// Exhaustive match (no wildcard) mirroring `ProvableContracts.Claims.cliExitCode`
/// and `cliErrorClass` so adding a new `CliError` variant fails compilation here.
fn expected_code_and_class(err: &CliError) -> (u8, &'static str) {
    match err {
        CliError::Aprender(_) => (1, "aprender"),
        CliError::FileNotFound(_) => (3, "file_missing"),
        CliError::NotAFile(_) => (3, "file_missing"),
        CliError::MissingCompanionFile(_) => (3, "file_missing"),
        CliError::InvalidFormat(_) => (4, "invalid_input"),
        CliError::InvalidInput(_) => (4, "invalid_input"),
        CliError::InvalidModelFile { .. } => (4, "invalid_input"),
        CliError::ValidationFailed(_) => (5, "validation"),
        CliError::ModelLoadFailed(_) => (6, "model_load"),
        CliError::Io(_) => (7, "io"),
        CliError::InferenceFailed(_) => (8, "inference"),
        CliError::FeatureDisabled(_) => (9, "feature_disabled"),
        CliError::NetworkError(_) => (10, "network"),
        CliError::HttpNotFound(_) => (11, "http_not_found"),
        CliError::NotImplemented(_) => (12, "unimplemented_or_refused"),
        CliError::Refused(_) => (12, "unimplemented_or_refused"),
        CliError::ParityFailed(_) => (13, "parity"),
        CliError::BackendUnavailable(_) => (14, "backend_unavailable"),
        CliError::ConstraintRefused(_) => (15, "constraint_refused"),
    }
}

fn all_nineteen_variants() -> Vec<CliError> {
    vec![
        CliError::FileNotFound(PathBuf::from("missing.apr")),
        CliError::NotAFile(PathBuf::from("/tmp")),
        CliError::InvalidFormat("bad magic".to_string()),
        CliError::InvalidInput("bad json".to_string()),
        CliError::InvalidModelFile {
            format: "GGUF",
            message: "truncated".to_string(),
        },
        CliError::MissingCompanionFile("tokenizer.json not found".to_string()),
        CliError::Io(std::io::Error::new(std::io::ErrorKind::Other, "io")),
        CliError::ValidationFailed("invalid".to_string()),
        CliError::Aprender("core err".to_string()),
        CliError::ModelLoadFailed("load err".to_string()),
        CliError::InferenceFailed("infer err".to_string()),
        CliError::FeatureDisabled("cuda".to_string()),
        CliError::NetworkError("timeout".to_string()),
        CliError::HttpNotFound("404".to_string()),
        CliError::NotImplemented("stub".to_string()),
        CliError::ParityFailed("cosine".to_string()),
        CliError::BackendUnavailable("no gpu".to_string()),
        CliError::ConstraintRefused(ConstraintRefusal {
            kind: "SchemaInvalid",
            message: "SchemaInvalid: empty".to_string(),
            removed_by: None,
            finish_reason: None,
        }),
        CliError::Refused("BIO_ERR_FORMAT".to_string()),
    ]
}

#[test]
fn test_all_nineteen_cli_error_variants_nonzero_and_match_lean_table() {
    let variants = all_nineteen_variants();
    assert_eq!(variants.len(), 19, "must cover all 19 CliError variants");

    let mut distinct_codes = BTreeSet::new();
    let mut pairs = Vec::with_capacity(variants.len());

    for err in &variants {
        let (expected_code, class) = expected_code_and_class(err);
        let actual_code = err.exit_code_value();
        assert_eq!(
            actual_code, expected_code,
            "exit_code_value mismatch for {err:?}"
        );
        assert_ne!(actual_code, 0, "error {err:?} must never exit 0");
        assert!(
            (1..=15).contains(&actual_code),
            "error {err:?} exit code {actual_code} outside 1..=15"
        );
        assert_ne!(
            actual_code, 2,
            "error {err:?} must not collide with clap parse error code 2"
        );
        assert_eq!(
            err.exit_code(),
            ExitCode::from(actual_code),
            "exit_code() must wrap exit_code_value()"
        );
        assert_ne!(
            err.exit_code(),
            ExitCode::SUCCESS,
            "exit_code() must never equal ExitCode::SUCCESS"
        );
        distinct_codes.insert(actual_code);
        pairs.push((actual_code, class));
    }

    // 19 variants partition into exactly 14 distinct nonzero codes {1, 3..=15}.
    assert_eq!(distinct_codes.len(), 14);
    for (ci, ki) in &pairs {
        for (cj, kj) in &pairs {
            assert_eq!(
                ci == cj,
                ki == kj,
                "exit code equality must match failure class equality"
            );
        }
    }
}

#[test]
fn test_exit_code_12_collision_not_implemented_and_refused() {
    let unimpl = CliError::NotImplemented("option".to_string());
    let refused = CliError::Refused("BIO_ERR_LOSSY".to_string());
    assert_eq!(unimpl.exit_code_value(), 12);
    assert_eq!(refused.exit_code_value(), 12);
}
