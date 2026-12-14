//! Gate and action contract RDF extractor (`contracts/gates/*.yaml`, `contracts/actions/*.yaml`)
//! with independent completeness enforcement (`#8380`).
use crate::ontology::rdf::{iri, iri_path, ont, Graph, Term, PROV_ENTITY, RDF_TYPE};
use serde::{de::DeserializeOwned, Deserialize};
use std::{collections::BTreeSet, fs, path::Path};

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
type Seen = BTreeSet<String>;
type Strs<'a> = (&'a str, &'a str, &'a str);
type Lists<'a> = (&'a [String], &'a [String], &'a [StepYaml]);
fn err(m: impl std::fmt::Display) -> GateExtractError {
    GateExtractError(format!("UNMEASURED: {m}"))
}
fn req<'a>(ctx: &str, f: &str, v: &'a str) -> Res<&'a str> {
    (!v.trim().is_empty())
        .then_some(v)
        .ok_or_else(|| err(format!("empty `{f}` in `{ctx}`")))
}
fn emit_str(g: &mut Graph, s: &str, pred: &str, val: &str) {
    g.insert(s.to_string(), gate(pred), Term::string(val));
}
fn parse_yaml<T: DeserializeOwned>(root: &Path, rel: &str) -> Res<T> {
    let raw = fs::read_to_string(root.join(rel)).map_err(|e| err(format!("{rel}: {e}")))?;
    serde_yaml::from_str(&raw).map_err(|e| err(format!("invalid `{rel}`: {e}")))
}
fn walk_yaml_rel(root: &Path, sub: &str, out: &mut Seen) -> Res<()> {
    match fs::symlink_metadata(root.join(sub)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(err(format!("stat `{sub}`: {e}"))),
        Ok(m) if m.file_type().is_symlink() || !m.is_dir() => return Err(err(sub)),
        Ok(_) => {}
    }
    for res in fs::read_dir(root.join(sub)).map_err(|e| err(format!("read `{sub}`: {e}")))? {
        let entry = res.map_err(|e| err(format!("read `{sub}`: {e}")))?;
        let fname = entry.file_name();
        let name = fname.to_str().ok_or_else(|| err("non-UTF-8"))?;
        let rel = format!("{sub}/{name}");
        let ft = entry.file_type().map_err(err)?;
        if ft.is_symlink() {
            return Err(err(format!("symlink `{rel}`")));
        }
        if ft.is_file() && Path::new(name).extension().and_then(|e| e.to_str()) == Some("yaml") {
            out.insert(rel);
        }
    }
    Ok(())
}
fn emit(g: &mut Graph, m: [&str; 4], s: Strs<'_>, l: Lists<'_>, seen: &mut Seen) -> Res<usize> {
    let ([kind, stem, class, rel], (id, pred, fals), (unm, prf, steps)) = (m, s, l);
    if !seen.insert(req(rel, "id", id)?.to_string()) {
        return Err(err(format!("duplicate contract id `{id}` in `{rel}`")));
    }
    let subj = iri(&format!("{kind}-contract"), stem);
    g.insert(subj.clone(), RDF_TYPE, Term::iri(gate(class)));
    g.insert(subj.clone(), RDF_TYPE, Term::iri(PROV_ENTITY));
    emit_str(g, &subj, "id", id);
    emit_str(g, &subj, "file", rel);
    emit_str(g, &subj, "predicate", req(rel, "predicate", pred)?);
    emit_str(g, &subj, "falsifier", req(rel, "falsifier", fals)?);
    for (p, xs) in [("unmeasuredCase", unm), ("proof", prf)] {
        for v in xs {
            emit_str(g, &subj, p, req(rel, p, v)?);
        }
    }
    for (idx, step) in steps.iter().enumerate() {
        let n = iri_path("gate-step", &[kind, stem, &idx.to_string()]);
        g.insert(subj.clone(), gate("step"), Term::iri(&n));
        g.insert(n.clone(), RDF_TYPE, Term::iri(gate("Step")));
        emit_str(g, &n, "id", req(rel, "step.id", &step.id)?);
        g.insert(n.clone(), gate("order"), Term::integer(idx as u64));
        emit_str(g, &n, "run", req(rel, "step.run", &step.run)?);
    }
    Ok(steps.len())
}
fn parse_exp(files: &[String]) -> Res<Seen> {
    let mut exp = Seen::new();
    for raw in files {
        let norm = req("expected_files", "entry", &raw.replace('\\', "/"))?.to_string();
        if !exp.insert(norm.clone()) {
            return Err(err(format!("duplicate expected_files `{norm}`")));
        }
    }
    Ok(exp)
}

/// Extract gate and action contracts under `root` into `graph`, enforcing completeness against `expected_files`.
///
/// # Errors
/// Returns an `UNMEASURED` [`GateExtractError`] on empty corpus, completeness mismatch, or strict YAML error.
pub fn extract(root: &Path, expected_files: &[String], graph: &mut Graph) -> Res<GateExtractStats> {
    let cm = fs::symlink_metadata(root.join("contracts"));
    if cm.is_ok_and(|m| m.file_type().is_symlink() || !m.is_dir()) {
        return Err(err("`contracts` not a real dir"));
    }
    let mut discovered = Seen::new();
    walk_yaml_rel(root, GATES_DIR, &mut discovered)?;
    walk_yaml_rel(root, ACTIONS_DIR, &mut discovered)?;
    let exp = parse_exp(expected_files)?;
    if exp.is_empty() && discovered.is_empty() {
        return Err(err(format!("empty corpus under `{}`", root.display())));
    }
    if discovered != exp {
        let miss: Vec<_> = exp.difference(&discovered).collect();
        let extra: Vec<_> = discovered.difference(&exp).collect();
        return Err(err(format!("mismatch {miss:?} / {extra:?}")));
    }
    let mut stats = GateExtractStats::default();
    let (mut seen_c, mut seen_g) = (Seen::new(), Seen::new());
    for rel in &discovered {
        let stem = rel.strip_suffix(".yaml").unwrap_or(rel);
        let stem = stem.rsplit('/').next().unwrap_or(stem);
        stats.steps += if rel.starts_with("contracts/gates/") {
            let d: GateContractYaml = parse_yaml(root, rel)?;
            let gid = req(rel, "gate.id", &d.gate.id)?;
            if !seen_g.insert(gid.to_string()) {
                return Err(err(format!("duplicate gate id `{gid}` in `{rel}`")));
            }
            let s = (&*d.id, &*d.predicate, &*d.falsifier);
            let l = (&*d.unmeasured, &*d.proofs, &*d.steps);
            let n = emit(graph, ["gate", stem, "Contract", rel], s, l, &mut seen_c)?;
            let g = iri("gate", gid);
            graph.insert(iri("gate-contract", stem), gate("gate"), Term::iri(&g));
            graph.insert(g.clone(), RDF_TYPE, Term::iri(gate("Gate")));
            graph.insert(g.clone(), RDF_TYPE, Term::iri(PROV_ENTITY));
            let sh = req(rel, "gate.script_hash", &d.gate.script_hash)?;
            let rh = req(rel, "gate.regenerated_hash", &d.gate.regenerated_hash)?;
            emit_str(graph, &g, "id", gid);
            emit_str(graph, &g, "scriptHash", sh);
            emit_str(graph, &g, "regeneratedHash", rh);
            stats.gate_contracts += 1;
            stats.gates += 1;
            n
        } else {
            let d: ActionContractYaml = parse_yaml(root, rel)?;
            let s = (&*d.id, &*d.predicate, &*d.falsifier);
            let l = (&*d.unmeasured, &*d.proofs, &*d.steps);
            let m = ["action", stem, "ActionContract", rel];
            stats.action_contracts += 1;
            emit(graph, m, s, l, &mut seen_c)?
        };
        stats.extracted_files += 1;
    }
    stats.expected_files = exp.len();
    Ok(stats)
}
