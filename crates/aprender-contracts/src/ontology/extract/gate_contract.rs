//! Gate and action contract RDF extractor (`contracts/gates/*.yaml`, `contracts/actions/*.yaml`)
//! with independent completeness enforcement (`#8380`).

use std::collections::BTreeSet;
use std::path::Path;

use serde::{de::DeserializeOwned, Deserialize};

use crate::ontology::rdf::{iri, iri_path, ont, Graph, Term, PROV_ENTITY, RDF_TYPE};

pub const GATES_DIR: &str = "contracts/gates";
pub const ACTIONS_DIR: &str = "contracts/actions";

/// A `gate:*` vocabulary term (`https://ont.paiml.dev/v1alpha1/gate/<name>`).
#[must_use]
pub fn gate(name: &str) -> String {
    ont(&format!("gate/{name}"))
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StepYaml {
    pub id: String,
    pub run: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct GateRefYaml {
    pub id: String,
    pub script_hash: String,
    pub regenerated_hash: String,
}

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

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct GateExtractError(pub String);

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GateExtractStats {
    pub expected_files: usize,
    pub extracted_files: usize,
    pub gate_contracts: usize,
    pub action_contracts: usize,
    pub gates: usize,
    pub steps: usize,
}

type Res<T> = Result<T, GateExtractError>;

fn walk_yaml_rel(root: &Path, sub: &str, out: &mut BTreeSet<String>) -> Res<()> {
    let dir = root.join(sub);
    if !dir.exists() {
        return Ok(());
    }
    let entries = std::fs::read_dir(&dir)
        .map_err(|e| GateExtractError(format!("UNMEASURED: cannot read `{sub}`: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("yaml") {
            out.insert(format!("{sub}/{}", entry.file_name().to_string_lossy()));
        }
    }
    Ok(())
}

fn parse_yaml<T: DeserializeOwned>(root: &Path, rel: &str) -> Res<T> {
    let raw = std::fs::read_to_string(root.join(rel))
        .map_err(|e| GateExtractError(format!("UNMEASURED: cannot read `{rel}`: {e}")))?;
    serde_yaml::from_str(&raw)
        .map_err(|e| GateExtractError(format!("UNMEASURED: invalid contract `{rel}`: {e}")))
}

fn emit_str(g: &mut Graph, s: &str, pred: &str, val: &str) {
    g.insert(s.to_string(), gate(pred), Term::string(val));
}

fn emit_contract(g: &mut Graph, meta: [&str; 5], d: &ActionContractYaml) {
    let [subj, kind, stem, class, rel] = meta;
    g.insert(subj.to_string(), RDF_TYPE, Term::iri(gate(class)));
    g.insert(subj.to_string(), RDF_TYPE, Term::iri(PROV_ENTITY));
    emit_str(g, subj, "id", &d.id);
    emit_str(g, subj, "file", rel);
    emit_str(g, subj, "predicate", &d.predicate);
    emit_str(g, subj, "falsifier", &d.falsifier);
    for v in &d.unmeasured {
        emit_str(g, subj, "unmeasuredCase", v);
    }
    for v in &d.proofs {
        emit_str(g, subj, "proof", v);
    }
    for (idx, step) in d.steps.iter().enumerate() {
        let s = iri_path("gate-step", &[kind, stem, &idx.to_string()]);
        g.insert(subj.to_string(), gate("step"), Term::iri(&s));
        g.insert(s.clone(), RDF_TYPE, Term::iri(gate("Step")));
        emit_str(g, &s, "id", &step.id);
        g.insert(s.clone(), gate("order"), Term::integer(idx as u64));
        emit_str(g, &s, "run", &step.run);
    }
}

/// Extract gate and action contracts under `root` into `graph`, enforcing completeness against `expected_files`.
///
/// # Errors
/// Returns an `UNMEASURED` [`GateExtractError`] on empty corpus, completeness mismatch, or strict YAML error.
pub fn extract(root: &Path, expected_files: &[String], graph: &mut Graph) -> Res<GateExtractStats> {
    let mut discovered = BTreeSet::new();
    walk_yaml_rel(root, GATES_DIR, &mut discovered)?;
    walk_yaml_rel(root, ACTIONS_DIR, &mut discovered)?;
    let exp: BTreeSet<String> = expected_files
        .iter()
        .map(|s| s.replace('\\', "/"))
        .collect();
    if exp.is_empty() && discovered.is_empty() {
        return Err(GateExtractError(format!(
            "UNMEASURED: no gate or action contracts under `{}`",
            root.display()
        )));
    }
    if discovered != exp {
        let missing: Vec<_> = exp.difference(&discovered).collect();
        let extra: Vec<_> = discovered.difference(&exp).collect();
        return Err(GateExtractError(format!(
            "UNMEASURED: completeness mismatch (expected {}, discovered {}); missing: {missing:?}; extra: {extra:?}",
            exp.len(),
            discovered.len(),
        )));
    }
    let mut stats = GateExtractStats {
        expected_files: exp.len(),
        ..Default::default()
    };
    for rel in &discovered {
        let stem = rel
            .strip_suffix(".yaml")
            .and_then(|s| s.rsplit('/').next())
            .unwrap_or(rel);
        let steps_len = if rel.starts_with("contracts/gates/") {
            let d: GateContractYaml = parse_yaml(root, rel)?;
            let (c, g) = (iri("gate-contract", stem), iri("gate", &d.gate.id));
            let ac = ActionContractYaml {
                id: d.id,
                steps: d.steps,
                predicate: d.predicate,
                unmeasured: d.unmeasured,
                falsifier: d.falsifier,
                proofs: d.proofs,
            };
            emit_contract(graph, [&c, "gate", stem, "Contract", rel], &ac);
            graph.insert(c, gate("gate"), Term::iri(&g));
            graph.insert(g.clone(), RDF_TYPE, Term::iri(gate("Gate")));
            graph.insert(g.clone(), RDF_TYPE, Term::iri(PROV_ENTITY));
            emit_str(graph, &g, "id", &d.gate.id);
            emit_str(graph, &g, "scriptHash", &d.gate.script_hash);
            emit_str(graph, &g, "regeneratedHash", &d.gate.regenerated_hash);
            stats.gate_contracts += 1;
            stats.gates += 1;
            ac.steps.len()
        } else {
            let d: ActionContractYaml = parse_yaml(root, rel)?;
            let c = iri("action-contract", stem);
            emit_contract(graph, [&c, "action", stem, "ActionContract", rel], &d);
            stats.action_contracts += 1;
            d.steps.len()
        };
        stats.steps += steps_len;
        stats.extracted_files += 1;
    }
    Ok(stats)
}
