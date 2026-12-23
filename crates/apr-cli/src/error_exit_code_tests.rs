//! The exit code of every kind of `CliError`, compared with the Lean model in
//! `ProvableContracts/Theorems/Claims/DataAndCommands.lean`
//! (contracts/aprender/apr-cli-v1.yaml, `exit_code_semantics` and `exit_code_tells_failure`).

use super::*;

/// The rows of `ErrorKind.exitCode` and `ErrorKind.failure` in the Lean file.
///
/// The `match` has no `_` on purpose: a new kind of error does not compile here before it has a
/// row, and the Lean file needs the same one.
fn lean_row(error: &CliError) -> (u8, &'static str) {
    match error {
        CliError::FileNotFound(_) => (3, "file missing"),
        CliError::NotAFile(_) => (3, "file missing"),
        CliError::MissingCompanionFile(_) => (3, "file missing"),
        CliError::InvalidFormat(_) => (4, "input unreadable"),
        CliError::InvalidInput(_) => (4, "input unreadable"),
        CliError::InvalidModelFile { .. } => (4, "input unreadable"),
        CliError::Io(_) => (7, "io"),
        CliError::ValidationFailed(_) => (5, "validation failed"),
        CliError::Aprender(_) => (1, "aprender"),
        CliError::ModelLoadFailed(_) => (6, "model load failed"),
        CliError::InferenceFailed(_) => (8, "inference failed"),
        CliError::FeatureDisabled(_) => (9, "feature disabled"),
        CliError::NetworkError(_) => (10, "network error"),
        CliError::HttpNotFound(_) => (11, "http not found"),
        CliError::NotImplemented(_) => (12, "not done"),
        CliError::ParityFailed(_) => (13, "parity failed"),
        CliError::BackendUnavailable(_) => (14, "backend unavailable"),
        CliError::ConstraintRefused(_) => (15, "constraint refused"),
        CliError::Refused(_) => (12, "not done"),
    }
}

/// One error of each of the 19 kinds.
fn one_of_each_kind() -> Vec<CliError> {
    let text = || "x".to_string();
    vec![
        CliError::FileNotFound(PathBuf::from("x")),
        CliError::NotAFile(PathBuf::from("x")),
        CliError::InvalidFormat(text()),
        CliError::InvalidInput(text()),
        CliError::InvalidModelFile {
            format: "GGUF",
            message: text(),
        },
        CliError::MissingCompanionFile(text()),
        CliError::Io(std::io::Error::other("x")),
        CliError::ValidationFailed(text()),
        CliError::Aprender(text()),
        CliError::ModelLoadFailed(text()),
        CliError::InferenceFailed(text()),
        CliError::FeatureDisabled(text()),
        CliError::NetworkError(text()),
        CliError::HttpNotFound(text()),
        CliError::NotImplemented(text()),
        CliError::ParityFailed(text()),
        CliError::BackendUnavailable(text()),
        CliError::ConstraintRefused(ConstraintRefusal {
            kind: "SchemaInvalid",
            message: text(),
            removed_by: None,
            finish_reason: None,
        }),
        CliError::Refused(text()),
    ]
}

#[test]
fn every_error_kind_has_the_exit_code_of_the_lean_model() {
    let errors = one_of_each_kind();
    let kinds: std::collections::HashSet<_> = errors.iter().map(std::mem::discriminant).collect();
    assert_eq!(kinds.len(), 19, "each kind once");
    for error in &errors {
        let code = error.exit_code_value();
        assert_eq!(code, lean_row(error).0, "{error:?}");
        assert_eq!(error.exit_code(), ExitCode::from(code), "{error:?}");
        assert!((1..=15).contains(&code), "0 is success: {error:?}");
        assert_ne!(code, 2, "2 is a refused command line: {error:?}");
    }
}

#[test]
fn two_error_kinds_share_an_exit_code_only_for_the_same_failure() {
    let errors = one_of_each_kind();
    for a in &errors {
        for b in &errors {
            assert_eq!(
                a.exit_code_value() == b.exit_code_value(),
                lean_row(a).1 == lean_row(b).1,
                "{a:?} and {b:?}"
            );
        }
    }
}
