//! Contract kinds — declare which validation rules apply to a YAML file.

use serde::{Deserialize, Serialize};

/// The kind of contract artifact. Determines which validation rules apply.
///
/// - `Kernel` (default): a mathematical kernel contract — the provability
///   invariant applies (must have `proof_obligations`, `falsification_tests`,
///   `kani_harnesses`).
/// - `Registry`: a data registry (lookup tables, enum definitions, config
///   bounds) — exempt from provability, validated for `metadata` + entries.
/// - `ModelFamily`: architecture metadata (`HuggingFace` family descriptors,
///   size variants, vendor) — exempt from provability, validated for
///   `metadata` fields. Custom top-level fields are preserved but not
///   enforced by the kernel schema.
/// - `ModelFamilyVariant`: a concrete size variant of a model family
///   (e.g. Llama 370M sovereign). Freezes hyperparameters (vocab, hidden
///   dim, layer count) and delta-dispatches invariants from the parent
///   family. Exempt from provability.
/// - `Tokenizer`: a concrete tokenizer contract — vocab bounds, required
///   special tokens, round-trip gate, normalization form. Exempt from
///   provability (gates are byte-exact tests, not Kani harnesses).
/// - `TrainingLoop`: a training-loop contract — loss schedule, optimizer
///   config, gradient-clipping policy, checkpoint cadence. Exempt from
///   provability; validated for `metadata` + schedule fields.
/// - `PretrainingCorpus`: a pretraining-corpus contract — dataset source,
///   license, total-bytes bound, shard layout. Exempt from provability.
/// - `TrainingPreconditionGate`: a hard precondition gate that must be
///   satisfied before training starts (e.g. Chinchilla compute-optimal
///   token/parameter ratio, GPU memory floor, dataset checksum). Exempt
///   from provability; validated for `metadata` + gate-formula fields.
/// - `CorpusAssembly`: a multi-source corpus assembly pipeline contract —
///   declares input shards, dedup strategy, license-merge policy, and
///   output manifest. Exempt from provability.
/// - `Pattern`: a cross-cutting verification pattern (threading safety,
///   async safety, compute parity) that applies across multiple kernels.
///   Exempt from the kernel provability invariant but still validated for
///   metadata and any proof/falsification data present.
/// - `Schema`: a generic reference/schema document — exempt from provability,
///   validated only for `metadata.id`, `metadata.version`, `metadata.description`,
///   and `metadata.references`.
/// - `Kaizen`: an improvement record — a dated, ticketed statement that a
///   specific waste was removed, pinned by a `baseline:` → `target:` delta.
///   Exempt from the kernel provability invariant (a kaizen record is a
///   measurement, not a theorem) but held to its OWN falsifiability rules by
///   `validate_kaizen` (KAIZEN-001..006): it must name itself, declare a
///   status from a closed vocabulary, state something that can fail, and — if
///   it pins a baseline/target — actually claim a movement, in a direction
///   that does not contradict its own cost metrics.
/// - `Simulation`: the closed shape of a simulation spec or receipt (SIM3D,
///   aprender#7245): a spec file read through the `type: json` extractor and
///   graded by a closed shape. Exempt from the kernel provability invariant (it
///   proves a document is well formed, not a theorem) but held to its own rules
///   by `validate_simulation` (SIM-001..002): it must declare a shape and a
///   falsification test that can fail.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum ContractKind {
    #[default]
    Kernel,
    Registry,
    ModelFamily,
    ModelFamilyVariant,
    Tokenizer,
    TrainingLoop,
    PretrainingCorpus,
    TrainingPreconditionGate,
    CorpusAssembly,
    Pattern,
    Schema,
    /// A kaizen improvement record (`contracts/*/kaizen/*.yaml`). See the
    /// module docs above and `schema::kaizen` for the KAIZEN-001..006 rules.
    Kaizen,
    /// A head-to-head BEAT benchmark: a committed, CI-wired claim that aprender
    /// beats an incumbent (sklearn / PyTorch / Unsloth / Ollama) on a canonical
    /// task, with a pinned baseline that fails CI on regression. The measurement
    /// backbone for the four-pillar "replace AND beat" mission (PMAT-741).
    BeatBenchmark,
    /// A simulation spec or receipt shape (SIM3D, aprender#7245).
    Simulation,
    /// A self-contained WASM shareable artifact bundle (APR-SHARE-VERIFY-001).
    Wasm,
    /// A Jupyter notebook shareable artifact bundle (APR-SHARE-VERIFY-001).
    Notebook,
}

impl std::fmt::Display for ContractKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Kernel => "kernel",
            Self::Registry => "registry",
            Self::ModelFamily => "model-family",
            Self::ModelFamilyVariant => "model-family-variant",
            Self::Tokenizer => "tokenizer",
            Self::TrainingLoop => "training-loop",
            Self::PretrainingCorpus => "pretraining-corpus",
            Self::TrainingPreconditionGate => "training-precondition-gate",
            Self::CorpusAssembly => "corpus-assembly",
            Self::Pattern => "pattern",
            Self::Schema => "schema",
            Self::Kaizen => "kaizen",
            Self::BeatBenchmark => "beat-benchmark",
            Self::Simulation => "simulation",
            Self::Wasm => "wasm",
            Self::Notebook => "notebook",
        };
        write!(f, "{s}")
    }
}

#[cfg(test)]
mod beat_benchmark_tests {
    use super::*;
    use crate::error::Severity;
    use crate::schema::{parse_contract_str, validate_contract};

    /// BeatBenchmark serde round-trips through its kebab-case "beat-benchmark".
    #[test]
    fn beat_benchmark_kind_round_trips() {
        assert_eq!(ContractKind::BeatBenchmark.to_string(), "beat-benchmark");
        let k: ContractKind = serde_yaml::from_str("beat-benchmark").unwrap();
        assert_eq!(k, ContractKind::BeatBenchmark);
    }

    /// The pilot beat contract (contracts/beat-sklearn-iris-v1.yaml) parses as a
    /// BeatBenchmark and validates with zero Error-severity violations (PMAT-741).
    #[test]
    fn pilot_beat_contract_validates() {
        let Some(yaml_owned) = crate::schema::workspace_contract_or_skip(
            "pilot_beat_contract_validates",
            "beat-sklearn-iris-v1.yaml",
        ) else {
            return;
        };
        let yaml: &str = &yaml_owned;
        let contract = parse_contract_str(yaml).expect("pilot beat contract parses");
        assert_eq!(contract.kind(), ContractKind::BeatBenchmark);
        let errors: Vec<_> = validate_contract(&contract)
            .into_iter()
            .filter(|v| v.severity == Severity::Error)
            .collect();
        assert!(
            errors.is_empty(),
            "pilot beat contract has errors: {errors:?}"
        );
    }
}

#[cfg(test)]
mod simulation_tests {
    use super::*;
    use crate::schema::{parse_contract_str, validate_contract};

    fn rules(yaml: &str) -> Vec<String> {
        let c = parse_contract_str(yaml).expect("parses");
        assert_eq!(c.kind(), ContractKind::Simulation);
        validate_contract(&c).into_iter().map(|v| v.rule).collect()
    }

    const HEAD: &str = "metadata:\n  version: \"1.0.0\"\n  kind: simulation\n  description: a simulation spec shape\n  references: [\"aprender#7245\"]\n";

    #[test]
    fn simulation_kind_round_trips() {
        assert_eq!(ContractKind::Simulation.to_string(), "simulation");
        let k: ContractKind = serde_yaml::from_str("simulation").unwrap();
        assert_eq!(k, ContractKind::Simulation);
    }

    #[test]
    fn a_simulation_contract_without_a_shape_is_sim_001() {
        let y = format!("{HEAD}falsification_tests:\n  - id: F-1\n    rule: r\n    prediction: p\n    test: t\n    if_fails: f\n");
        let r = rules(&y);
        assert!(r.iter().any(|x| x == "SIM-001"), "{r:?}");
        assert!(!r.iter().any(|x| x == "SIM-002"), "{r:?}");
    }

    #[test]
    fn a_simulation_contract_with_a_vacuous_shape_value_is_sim_001() {
        let tail = "falsification_tests:\n  - id: F-1\n    rule: r\n    prediction: p\n    test: t\n    if_fails: f\n";
        for vacuous in [
            "shape: null\n",
            "shape: {}\n",
            "shape: todo\n",
            "shapes: []\n",
            "shapes:\n",
            "shapes: todo\n",
        ] {
            let r = rules(&format!("{HEAD}{vacuous}{tail}"));
            assert!(r.iter().any(|x| x == "SIM-001"), "{vacuous:?}: {r:?}");
        }
        let ok = rules(&format!(
            "{HEAD}shapes:\n  - id: a\n    closed: true\n{tail}"
        ));
        assert!(!ok.iter().any(|x| x == "SIM-001"), "{ok:?}");
    }

    #[test]
    fn a_simulation_contract_without_a_falsifier_is_sim_002() {
        let y = format!("{HEAD}shape:\n  targetClass: sim:Simulation\n  closed: true\n");
        let r = rules(&y);
        assert!(r.iter().any(|x| x == "SIM-002"), "{r:?}");
        assert!(!r.iter().any(|x| x == "SIM-001"), "{r:?}");
    }

    #[test]
    fn a_simulation_contract_with_both_raises_neither() {
        let y = format!("{HEAD}shape:\n  targetClass: sim:Simulation\n  closed: true\nfalsification_tests:\n  - id: F-1\n    rule: r\n    prediction: p\n    test: t\n    if_fails: f\n");
        let r = rules(&y);
        assert!(!r.iter().any(|x| x.starts_with("SIM-")), "{r:?}");
    }
}

#[cfg(test)]
mod share_verify_kind_tests {
    use super::*;
    use crate::error::Severity;
    use crate::schema::{parse_contract_str, validate_contract};

    #[test]
    fn wasm_and_notebook_kinds_round_trip_and_validate() {
        for (raw, expected) in [
            ("wasm", ContractKind::Wasm),
            ("notebook", ContractKind::Notebook),
        ] {
            assert_eq!(expected.to_string(), raw);
            let parsed: ContractKind = serde_yaml::from_str(raw).unwrap();
            assert_eq!(parsed, expected);

            let yaml = format!(
                "metadata:\n  version: \"1.0.0\"\n  kind: {raw}\n  description: shareable {raw} artifact\n  references: [\"APR-SHARE-VERIFY-001\"]\nequations:\n  eq_1:\n    formula: \"y = f(x)\"\nfalsification_tests:\n  - id: F-1\n    rule: r\n    prediction: p\n    test: t\n    if_fails: f\n"
            );
            let contract = parse_contract_str(&yaml).unwrap();
            assert_eq!(contract.kind(), expected);
            assert!(!contract.requires_proofs());
            let errors: Vec<_> = validate_contract(&contract)
                .into_iter()
                .filter(|v| v.severity == Severity::Error)
                .collect();
            assert!(errors.is_empty(), "{raw} errors: {errors:?}");
        }
    }
}
