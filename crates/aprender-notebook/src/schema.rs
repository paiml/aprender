//! The notebook file, `<name>.nb.yaml` (Part II, Section 4).
//!
//! Parsing is strict: an unknown key, a duplicate key, a non-finite typeless float or a
//! YAML 1.1 boolean spelling (`yes`, `on`) is refused. Parsing checks syntax and field
//! types only; every cross-field rule is a shape ([`crate::shapes`]).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

/// `draft` or `finalized`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// Hashes may be missing and `requires.apr` may be a range.
    Draft,
    /// Every hash pinned, one exact `apr` version, a chain head.
    Finalized,
}

/// The comparison class of an output (Part IV, Section 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompareClass {
    /// Byte-identical.
    Bytes,
    /// Within a named float bound.
    Float,
    /// Within a declared metric tolerance.
    Metric,
}

/// A named numeric bound, e.g. `{ name: subspace, value: 1.0e-6 }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bound {
    /// The bound's name (the distance it measures).
    pub name: String,
    /// Its value.
    pub value: f64,
}

/// `requires:`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requires {
    /// The `apr` version requirement: a range in a draft, `=X.Y.Z` when finalized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apr: Option<String>,
}

/// One pinned input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    /// Identifier, read by steps as `inputs.<id>`.
    pub id: String,
    /// Path relative to the notebook.
    pub path: String,
    /// SHA-256 of the file's bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// One declared output of a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// Identifier, read by later steps as `<step id>.<id>`.
    pub id: String,
    /// Recorded hash (a result, not part of the declaration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Repeats the manifest's class; must equal it when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare: Option<CompareClass>,
    /// The float bound for a `float` output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
    /// The metric tolerance for a `metric` output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<Value>,
}

/// An `inert` step body: imported code kept as text; it never runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inert {
    /// Source language, e.g. `python`.
    pub language: String,
    /// The source text.
    pub source: String,
}

/// A stored cell output kept from an import; shown, never compared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedOutput {
    /// Identifier.
    pub id: String,
    /// Media type, e.g. `image/png`.
    pub media_type: String,
    /// SHA-256 of the stored bytes.
    pub sha256: String,
}

/// The four step kinds (Part II, Section 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepKind {
    /// Text.
    Prose,
    /// One call to a registered primitive.
    Primitive,
    /// One declared call to an outside tool (Part VII; refused until Phase 3).
    External,
    /// Imported code kept as text.
    Inert,
}

impl StepKind {
    /// The kind's name as written in the file and the record.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prose => "prose",
            Self::Primitive => "primitive",
            Self::External => "external",
            Self::Inert => "inert",
        }
    }

    /// `primitive` and `external` steps compute; `prose` and `inert` never run.
    #[must_use]
    pub fn is_compute(self) -> bool {
        matches!(self, Self::Primitive | Self::External)
    }
}

/// One step. Exactly one of `prose`, `primitive`, `external`, `inert` must be set; that is
/// a shape (`NB-KIND-001`), not a parse rule, so a malformed step is reported by id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    /// Identifier, unique among steps.
    pub id: String,
    /// `prose:` text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prose: Option<String>,
    /// `primitive:` dotted name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primitive: Option<String>,
    /// `external:` declaration (Phase 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external: Option<Value>,
    /// `inert:` body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inert: Option<Inert>,
    /// Parameters.
    #[serde(rename = "with", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    /// Declared outputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Output>,
    /// Contract ids the step cites.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contracts: Vec<String>,
    /// Stored outputs from an import (inert steps only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imported_outputs: Vec<ImportedOutput>,
}

impl Step {
    /// Every kind key the step sets, in a fixed order.
    #[must_use]
    pub fn kinds(&self) -> Vec<StepKind> {
        let mut kinds = Vec::new();
        if self.prose.is_some() {
            kinds.push(StepKind::Prose);
        }
        if self.primitive.is_some() {
            kinds.push(StepKind::Primitive);
        }
        if self.external.is_some() {
            kinds.push(StepKind::External);
        }
        if self.inert.is_some() {
            kinds.push(StepKind::Inert);
        }
        kinds
    }

    /// The step's kind when it sets exactly one kind key.
    #[must_use]
    pub fn kind(&self) -> Option<StepKind> {
        match self.kinds().as_slice() {
            [one] => Some(*one),
            _ => None,
        }
    }
}

/// `record:`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// The hash of the last record entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_head: Option<String>,
    /// Path of the JSON-lines record log, relative to the notebook.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_path: Option<String>,
}

/// A parsed notebook.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Notebook {
    /// The notebook's name; seeds the genesis hash.
    pub notebook: String,
    /// Schema version; `1` is the only one defined.
    pub version: u32,
    /// `draft` or `finalized`.
    pub state: State,
    /// Version requirements.
    #[serde(default)]
    pub requires: Requires,
    /// Pinned inputs.
    #[serde(default)]
    pub inputs: Vec<Input>,
    /// Steps, run in file order.
    pub steps: Vec<Step>,
    /// The record pointer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<Record>,
}

/// Why a file is not a notebook.
#[derive(Debug, Error)]
pub enum ParseError {
    /// The YAML is malformed or does not fit the schema.
    #[error("not a notebook: {0}")]
    Schema(String),
}

impl ParseError {
    /// `4`: not a notebook.
    #[must_use]
    pub fn exit_code(&self) -> crate::ExitCode {
        crate::ExitCode::InputUnusable
    }
}

/// Parse YAML strictly into `T`.
///
/// # Errors
///
/// Returns [`ParseError::Schema`] on malformed YAML, an unknown or duplicate key, or a
/// value of the wrong type.
pub fn from_yaml_strict<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, ParseError> {
    serde_saphyr::from_str_with_options(
        text,
        serde_saphyr::options! {
            strict_booleans: true,
            duplicate_keys: serde_saphyr::options::DuplicateKeyPolicy::Error,
            merge_keys: serde_saphyr::MergeKeyPolicy::AsOrdinary,
            emit_comments: false,
            reject_non_finite_typeless_float: true,
        },
    )
    .map_err(|e| ParseError::Schema(e.to_string()))
}

impl Notebook {
    /// Parse a notebook from YAML text.
    ///
    /// # Errors
    ///
    /// See [`from_yaml_strict`].
    pub fn from_yaml_str(text: &str) -> Result<Self, ParseError> {
        from_yaml_strict(text)
    }

    /// The step with id `id`.
    #[must_use]
    pub fn step(&self, id: &str) -> Option<&Step> {
        self.steps.iter().find(|s| s.id == id)
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // `json!` expands to `to_value(..).unwrap()`
pub(crate) mod tests {
    use super::*;

    /// The Part II, Section 4 example, with real-shaped hashes.
    pub(crate) const EXAMPLE: &str = r#"
notebook: cohort-structure
version: 1
state: draft
requires:
  apr: ">=0.77.0"
inputs:
  - id: cohort
    path: data/cohort.vcf.gz
    sha256: "1111111111111111111111111111111111111111111111111111111111111111"
steps:
  - id: check
    primitive: bio.validate
    with: { file: inputs.cohort }
    contracts: [BIO-STRICT-001]

  - id: dosage
    primitive: bio.featurize.dosage
    with: { variants: inputs.cohort, haploid_policy: refuse }
    outputs:
      - { id: matrix }
    contracts: [BIO-CSR-001, BIO-DET-001]

  - id: note-qc
    prose: |
      The cohort passed the strict VCF grammar.

  - id: pca
    primitive: sparse.pca
    with: { matrix: dosage.matrix, impute: column-mean, components: 20, seed: 42 }
    outputs:
      - { id: pcs, compare: float, bound: { name: subspace, value: 1.0e-6 } }
"#;

    #[test]
    fn parses_the_spec_example() {
        let nb = Notebook::from_yaml_str(EXAMPLE).expect("parse");
        assert_eq!(nb.notebook, "cohort-structure");
        assert_eq!(nb.state, State::Draft);
        assert_eq!(nb.steps.len(), 4);
        assert_eq!(nb.steps[2].kind(), Some(StepKind::Prose));
        let pca = nb.step("pca").expect("pca");
        assert_eq!(pca.kind(), Some(StepKind::Primitive));
        assert_eq!(pca.params.get("components"), Some(&serde_json::json!(20)));
        let out = &pca.outputs[0];
        assert_eq!(out.compare, Some(CompareClass::Float));
        assert_eq!(out.bound.as_ref().map(|b| b.value), Some(1.0e-6));
        assert!(nb.record.is_none());
    }

    #[test]
    fn unknown_keys_are_refused_at_every_level() {
        let cases = [
            "notebook: a\nversion: 1\nstate: draft\nsteps: []\nextra: 1\n",
            "notebook: a\nversion: 1\nstate: draft\nrequires: { apr: x, rust: y }\nsteps: []\n",
            "notebook: a\nversion: 1\nstate: draft\ninputs: [{id: i, path: p, size: 3}]\nsteps: []\n",
            "notebook: a\nversion: 1\nstate: draft\nsteps: [{id: s, prose: t, code: x}]\n",
            "notebook: a\nversion: 1\nstate: draft\nsteps: [{id: s, primitive: p, outputs: [{id: o, colour: red}]}]\n",
            "notebook: a\nversion: 1\nstate: draft\nsteps: []\nrecord: { chain_head: x, signer: y }\n",
        ];
        for text in cases {
            assert!(Notebook::from_yaml_str(text).is_err(), "accepted: {text}");
        }
    }

    #[test]
    fn duplicate_keys_are_refused() {
        let text = "notebook: a\nnotebook: b\nversion: 1\nstate: draft\nsteps: []\n";
        assert!(Notebook::from_yaml_str(text).is_err());
    }

    #[test]
    fn bad_state_and_yaml11_booleans_are_refused() {
        assert!(
            Notebook::from_yaml_str("notebook: a\nversion: 1\nstate: done\nsteps: []\n").is_err()
        );
        let yes = "notebook: a\nversion: 1\nstate: draft\nsteps: [{id: s, primitive: p, outputs: [{id: o, compare: yes}]}]\n";
        assert!(Notebook::from_yaml_str(yes).is_err());
    }

    #[test]
    fn missing_required_fields_are_refused() {
        for text in [
            "version: 1\nstate: draft\nsteps: []\n",
            "notebook: a\nstate: draft\nsteps: []\n",
            "notebook: a\nversion: 1\nsteps: []\n",
            "notebook: a\nversion: 1\nstate: draft\n",
            "notebook: a\nversion: 1\nstate: draft\nsteps: [{prose: t}]\n",
        ] {
            assert!(Notebook::from_yaml_str(text).is_err(), "accepted: {text}");
        }
    }

    #[test]
    fn kinds_are_listed_not_collapsed() {
        let text = "notebook: a\nversion: 1\nstate: draft\nsteps:\n  - {id: two, prose: t, primitive: p}\n  - {id: none}\n";
        let nb = Notebook::from_yaml_str(text).expect("parse");
        assert_eq!(
            nb.steps[0].kinds(),
            vec![StepKind::Prose, StepKind::Primitive]
        );
        assert_eq!(nb.steps[0].kind(), None);
        assert!(nb.steps[1].kinds().is_empty());
        assert_eq!(nb.steps[1].kind(), None);
    }

    #[test]
    fn step_kind_names_and_compute_flag() {
        let table = [
            (StepKind::Prose, "prose", false),
            (StepKind::Primitive, "primitive", true),
            (StepKind::External, "external", true),
            (StepKind::Inert, "inert", false),
        ];
        for (k, name, compute) in table {
            assert_eq!(k.as_str(), name);
            assert_eq!(k.is_compute(), compute);
        }
    }

    #[test]
    fn inert_step_with_imported_outputs_parses() {
        let text = r#"
notebook: imported
version: 1
state: draft
steps:
  - id: cell-3
    inert: { language: python, source: "print(1)" }
    imported_outputs:
      - { id: out-0, media_type: text/plain, sha256: "2222222222222222222222222222222222222222222222222222222222222222" }
"#;
        let nb = Notebook::from_yaml_str(text).expect("parse");
        assert_eq!(nb.steps[0].kind(), Some(StepKind::Inert));
        assert_eq!(nb.steps[0].imported_outputs.len(), 1);
    }

    #[test]
    fn parse_error_exits_4() {
        let err = Notebook::from_yaml_str(":::").expect_err("bad yaml");
        assert_eq!(err.exit_code(), crate::ExitCode::InputUnusable);
        assert!(err.to_string().starts_with("not a notebook"));
    }
}
