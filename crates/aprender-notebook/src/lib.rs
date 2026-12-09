//! APR-NB-001 declarative notebook core (Slices 1 to 5).
//!
//! Spec: `docs/specifications/APR-BIO-NB-001-bio-core-and-declarative-notebook.md`, Part II.
//!
//! This crate holds the parts of the notebook that every command shares and that need no
//! primitive to exist yet:
//!
//! - [`schema`]: the `<name>.nb.yaml` file, parsed strictly (unknown keys and duplicate keys
//!   are refused);
//! - [`manifest`]: primitive manifests (`contracts/primitives/*.yaml`) and the registry that
//!   types step parameters;
//! - [`shapes`]: the declaration checks run before step one (Part II, Section 5);
//! - [`jcs`]: first-party RFC 8785 canonical JSON, the hashed form of the record;
//! - [`record`]: the append-only SHA-256 hash chain and its verifier (Part II, Section 7);
//! - [`blob`]: the content-addressed output store `.apr-nb/blobs/sha256-<hex>`;
//! - [`engine`]: the deterministic plan/run/verify engine (Slice 2): DAG order, primitive
//!   dispatch, blob persistence, the hash-chained record, and replay with tamper detection;
//! - [`report`]: canonical-JSON and text renderings of plans, runs, verifications and shape
//!   reports, each ending in its `apr` exit code (Slice 3);
//! - [`audit`]: `lint`, `score`, `comply` and strict `apr-notebook.toml` parsing (Slice 4;
//!   Part II, Section 8);
//! - [`extract`]: RDF / canonical N-Triples graph extraction for ontology shapes (Slice 5;
//!   Part IV, Section 4).
//!
//! The `apr notebook` CLI is a later slice.

#![forbid(unsafe_code)]

pub mod audit;
pub mod blob;
pub mod bundle;
pub mod cli_ops;
pub mod engine;
pub mod extract;
pub mod hash;
pub mod import;
pub mod jcs;
pub mod manifest;
pub mod record;
pub mod report;
pub mod schema;
pub mod shapes;

pub use audit::{
    comply, lint, score, version_matches, ComplyConfig, ComplyFailure, ComplyReport, ConfigError,
    ExternalAllow, ExternalDeterminism, ExternalReceipt, LintFinding, LintLevel, LintReport,
    LintRule, PluginPin, ScoreBreakdown, ScoreReport, VerifyOutcome, DEFAULT_SCORE_FLOOR,
    MAX_PROSE_GAP,
};
pub use blob::{BlobError, BlobStore};
pub use engine::{Engine, EngineError, Handlers, Primitive, RunEnv, RunRecord, VerifyReport};
pub use extract::{
    extract_graph, ContractCheck, ExtractInput, ExtractedGraph, Object, Subject,
    ToolManifestSummary, Triple, NB_NS, RDF_NS, XSD_NS,
};
pub use import::{
    import_ipynb, import_ipynb_to_yaml, ImportError, ImportReport, ImportedAttachment,
    IMPORTED_STATUS,
};
pub use manifest::{ParamType, PrimitiveManifest, Registry};
pub use record::{verify_chain, ChainError, ChainWriter, RecordLine};
pub use report::{exit_line, exit_name, ErrorReport, Report};
pub use schema::{Notebook, State, Step, StepKind};
pub use shapes::{check, CheckContext, Rule, ShapeReport, Violation};

/// Exit codes shared with the rest of `apr` (Part II, Section 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExitCode {
    /// `0`: pass.
    Pass = 0,
    /// `3`: an input (file, blob, tool) is missing.
    InputMissing = 3,
    /// `4`: input unusable (not a notebook, shape violation).
    InputUnusable = 4,
    /// `5`: a gate rejected the notebook (broken chain, output outside its rule).
    GateRejected = 5,
    /// `7`: unreadable.
    Unreadable = 7,
    /// `12`: not implemented in this phase.
    NotImplemented = 12,
    /// `15`: refused by a constraint.
    Refused = 15,
}

impl ExitCode {
    /// The process exit status.
    #[must_use]
    pub fn code(self) -> i32 {
        self as i32
    }
}

#[cfg(test)]
mod tests {
    use super::ExitCode;

    #[test]
    fn exit_codes_match_the_apr_table() {
        let table = [
            (ExitCode::Pass, 0),
            (ExitCode::InputMissing, 3),
            (ExitCode::InputUnusable, 4),
            (ExitCode::GateRejected, 5),
            (ExitCode::Unreadable, 7),
            (ExitCode::NotImplemented, 12),
            (ExitCode::Refused, 15),
        ];
        for (code, want) in table {
            assert_eq!(code.code(), want, "{code:?}");
        }
    }
}
