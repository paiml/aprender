//! Gate and action contract RDF extractor (`contracts/gates/*.yaml`, `contracts/actions/*.yaml`)
//! with independent completeness enforcement (`#8380`).

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Deserialize;

use crate::ontology::rdf::{iri, iri_path, ont, Graph, Term, PROV_ENTITY, RDF_TYPE};

/// Relative directory holding gate contracts.
pub const GATES_DIR: &str = "contracts/gates";
/// Relative directory holding action contracts.
pub const ACTIONS_DIR: &str = "contracts/actions";

/// A `gate:*` vocabulary term (`https://ont.paiml.dev/v1alpha1/gate/<name>`).
#[must_use]
pub fn gate(name: &str) -> String {
    ont(&format!("gate/{name}"))
}

/// One ordered step inside a gate or action contract.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StepYaml {
    pub id: String,
    pub run: String,
}

/// Gate implementation reference carrying script and regenerated hashes.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct GateRefYaml {
    pub id: String,
    pub script_hash: String,
    pub regenerated_hash: String,
}

/// Strict schema for `contracts/gates/*.yaml`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct GateContractYaml {
    pub id: String,
    pub gate: GateRefYaml,
    pub steps: Vec<StepYaml>,
    pub predicate: String,
    pub unmeasured: Vec<String>,
    pub falsifier: String,
    pub proofs: Vec<String>,
}

/// Strict schema for `contracts/actions/*.yaml`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ActionContractYaml {
    pub id: String,
    pub steps: Vec<StepYaml>,
    pub predicate: String,
    pub unmeasured: Vec<String>,
    pub falsifier: String,
    pub proofs: Vec<String>,
}

/// Refusal emitted when completeness fails or a contract file cannot be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateExtractError {
    pub message: String,
}

impl fmt::Display for GateExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GateExtractError {}

/// Counts produced by [`extract`] for completeness verification.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GateExtractStats {
    pub expected_files: usize,
    pub extracted_files: usize,
    pub gate_contracts: usize,
    pub action_contracts: usize,
    pub gates: usize,
    pub steps: usize,
}

struct ContractView<'a> {
    kind_tag: &'a str,
    stem: &'a str,
    class_name: &'a str,
    rel: &'a str,
    id: &'a str,
    steps: &'a [StepYaml],
    predicate: &'a str,
    unmeasured: &'a [String],
    falsifier: &'a str,
    proofs: &'a [String],
}

fn walk_yaml_rel(
    root: &Path,
    sub: &str,
    out: &mut BTreeSet<String>,
) -> Result<(), GateExtractError> {
    let dir = root.join(sub);
    if !dir.exists() {
        return Ok(());
    }
    let entries = std::fs::read_dir(&dir).map_err(|e| GateExtractError {
        message: format!("UNMEASURED: cannot read `{sub}`: {e}"),
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("yaml") {
            out.insert(format!("{sub}/{}", entry.file_name().to_string_lossy()));
        }
    }
    Ok(())
}

fn parse_yaml<T: DeserializeOwned>(root: &Path, rel: &str) -> Result<T, GateExtractError> {
    let raw = std::fs::read_to_string(root.join(rel)).map_err(|e| GateExtractError {
        message: format!("UNMEASURED: cannot read `{rel}`: {e}"),
    })?;
    serde_yaml::from_str(&raw).map_err(|e| GateExtractError {
        message: format!("UNMEASURED: invalid contract `{rel}`: {e}"),
    })
}

fn emit_body(g: &mut Graph, subj: &str, view: &ContractView<'_>) {
    g.insert(subj.to_string(), RDF_TYPE, Term::iri(gate(view.class_name)));
    g.insert(subj.to_string(), RDF_TYPE, Term::iri(PROV_ENTITY));
    g.insert(subj.to_string(), gate("id"), Term::string(view.id));
    g.insert(subj.to_string(), gate("file"), Term::string(view.rel));
    g.insert(
        subj.to_string(),
        gate("predicate"),
        Term::string(view.predicate),
    );
    g.insert(
        subj.to_string(),
        gate("falsifier"),
        Term::string(view.falsifier),
    );
    for item in view.unmeasured {
        g.insert(subj.to_string(), gate("unmeasuredCase"), Term::string(item));
    }
    for proof in view.proofs {
        g.insert(subj.to_string(), gate("proof"), Term::string(proof));
    }
    for (idx, step) in view.steps.iter().enumerate() {
        let s_iri = iri_path("gate-step", &[view.kind_tag, view.stem, &idx.to_string()]);
        g.insert(subj.to_string(), gate("step"), Term::iri(&s_iri));
        g.insert(s_iri.clone(), RDF_TYPE, Term::iri(gate("Step")));
        g.insert(s_iri.clone(), gate("id"), Term::string(&step.id));
        g.insert(s_iri.clone(), gate("order"), Term::integer(idx as u64));
        g.insert(s_iri, gate("run"), Term::string(&step.run));
    }
}

/// Extract gate and action contracts under `root` into `graph`, enforcing completeness against `expected_files`.
///
/// # Errors
/// Returns an `UNMEASURED` [`GateExtractError`] if zero files are found, `discovered != expected_files`, or any
/// contract file fails strict YAML parsing.
pub fn extract(
    root: &Path,
    expected_files: &[String],
    graph: &mut Graph,
) -> Result<GateExtractStats, GateExtractError> {
    let mut discovered = BTreeSet::new();
    walk_yaml_rel(root, GATES_DIR, &mut discovered)?;
    walk_yaml_rel(root, ACTIONS_DIR, &mut discovered)?;

    let expected: BTreeSet<String> = expected_files
        .iter()
        .map(|s| s.replace('\\', "/"))
        .collect();
    if expected.is_empty() && discovered.is_empty() {
        return Err(GateExtractError {
            message: format!(
                "UNMEASURED: no gate or action contracts under `{}`",
                root.display()
            ),
        });
    }
    if discovered != expected {
        let missing: Vec<&str> = expected
            .difference(&discovered)
            .map(String::as_str)
            .collect();
        let extra: Vec<&str> = discovered
            .difference(&expected)
            .map(String::as_str)
            .collect();
        return Err(GateExtractError {
            message: format!(
                "UNMEASURED: completeness mismatch (expected {}, discovered {}); missing: {missing:?}; extra: {extra:?}",
                expected.len(),
                discovered.len(),
            ),
        });
    }

    let mut stats = GateExtractStats {
        expected_files: expected.len(),
        ..GateExtractStats::default()
    };
    for rel in &discovered {
        let stem = Path::new(rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(rel);
        if rel.starts_with("contracts/gates/") {
            let doc: GateContractYaml = parse_yaml(root, rel)?;
            let c_iri = iri("gate-contract", stem);
            let g_iri = iri("gate", &doc.gate.id);
            emit_body(
                graph,
                &c_iri,
                &ContractView {
                    kind_tag: "gate",
                    stem,
                    class_name: "Contract",
                    rel,
                    id: &doc.id,
                    steps: &doc.steps,
                    predicate: &doc.predicate,
                    unmeasured: &doc.unmeasured,
                    falsifier: &doc.falsifier,
                    proofs: &doc.proofs,
                },
            );
            graph.insert(c_iri, gate("gate"), Term::iri(&g_iri));
            graph.insert(g_iri.clone(), RDF_TYPE, Term::iri(gate("Gate")));
            graph.insert(g_iri.clone(), RDF_TYPE, Term::iri(PROV_ENTITY));
            graph.insert(g_iri.clone(), gate("id"), Term::string(&doc.gate.id));
            graph.insert(
                g_iri.clone(),
                gate("scriptHash"),
                Term::string(&doc.gate.script_hash),
            );
            graph.insert(
                g_iri,
                gate("regeneratedHash"),
                Term::string(&doc.gate.regenerated_hash),
            );
            stats.gate_contracts += 1;
            stats.gates += 1;
            stats.steps += doc.steps.len();
        } else {
            let doc: ActionContractYaml = parse_yaml(root, rel)?;
            let c_iri = iri("action-contract", stem);
            emit_body(
                graph,
                &c_iri,
                &ContractView {
                    kind_tag: "action",
                    stem,
                    class_name: "ActionContract",
                    rel,
                    id: &doc.id,
                    steps: &doc.steps,
                    predicate: &doc.predicate,
                    unmeasured: &doc.unmeasured,
                    falsifier: &doc.falsifier,
                    proofs: &doc.proofs,
                },
            );
            stats.action_contracts += 1;
            stats.steps += doc.steps.len();
        }
        stats.extracted_files += 1;
    }
    Ok(stats)
}
