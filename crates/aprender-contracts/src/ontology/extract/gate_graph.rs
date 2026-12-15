//! Unified gate-graph RDF extractor (#8380): combines the gate/action contracts, forjar
//! configuration, and CI workflow/Makefile extractors into one sorted N-Triples graph.
//!
//! Fail-closed: any completeness mismatch or parse fault in any of the three extractors
//! returns `Err("UNMEASURED: ...")` naming the offending file or surface.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

use crate::ontology::extract::{ci_step_extract, forjar_extract, gate_contract};
use crate::ontology::rdf::Graph;

/// Optional independent expected-file lists (e.g. from `git ls-files`) for each extractor.
#[derive(Debug, Clone, Default)]
pub struct GateGraphExpected {
    /// Expected `contracts/gates/*.yaml` and `contracts/actions/*.yaml` relative paths.
    pub gate_contracts: Option<Vec<String>>,
    /// Expected `forjar.yaml` relative paths.
    pub forjar_files: Option<Vec<String>>,
    /// Expected `.github/workflows/*.{yml,yaml}` relative paths.
    pub workflows: Option<Vec<String>>,
}

/// Summary counts emitted alongside the unified gate graph.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GateGraphStats {
    pub gate_contract_files: usize,
    pub forjar_files: usize,
    pub total_triples: usize,
}

fn git_ls_matching(root: &Path, pathspecs: &[&str]) -> Result<Vec<String>, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .arg("ls-files")
        .arg("--")
        .args(pathspecs)
        .output()
        .map_err(|e| {
            format!(
                "UNMEASURED: git ls-files failed under `{}`: {e}",
                root.display()
            )
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "UNMEASURED: git ls-files exited {} under `{}`: {}",
            out.status,
            root.display(),
            stderr.trim()
        ));
    }
    let files: BTreeSet<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.replace('\\', "/"))
        .collect();
    Ok(files.into_iter().collect())
}

fn merge_graph(dst: &mut Graph, src: &Graph) {
    for t in src.iter() {
        dst.insert(t.subject.clone(), t.predicate.clone(), t.object.clone());
    }
}

/// Extract gate/action contracts, forjar resources, and CI steps under `root` into one
/// deterministic sorted RDF graph (no blank nodes).
///
/// When `expected` omits a file list, `git ls-files` is consulted independently to enforce
/// completeness (an extractor that silently skips a file is refused as `UNMEASURED`).
///
/// # Errors
/// Returns `Err("UNMEASURED: ...")` on any missing directory, completeness mismatch, or
/// unparseable file in any of the three extractors.
pub fn extract_all(
    root: &Path,
    expected: Option<&GateGraphExpected>,
) -> Result<(Graph, GateGraphStats), String> {
    let gate_expected = match expected.and_then(|e| e.gate_contracts.as_ref()) {
        Some(list) => list.clone(),
        None => git_ls_matching(
            root,
            &["contracts/gates/*.yaml", "contracts/actions/*.yaml"],
        )?,
    };
    let forjar_expected = match expected.and_then(|e| e.forjar_files.as_ref()) {
        Some(list) => list.clone(),
        None => {
            forjar_extract::git_ls_forjar_files(root).map_err(|e| format!("UNMEASURED: {e}"))?
        }
    };
    let wf_expected = match expected.and_then(|e| e.workflows.as_ref()) {
        Some(list) => Some(list.clone()),
        None => Some(git_ls_matching(
            root,
            &[".github/workflows/*.yml", ".github/workflows/*.yaml"],
        )?),
    };

    let mut graph = Graph::new();
    gate_contract::extract(root, &gate_expected, &mut graph)
        .map_err(|e| format!("UNMEASURED: {e}"))?;

    let discovered_forjar = forjar_extract::discover_forjar_files(root);
    let forjar_graph =
        forjar_extract::extract_from_files(root, &discovered_forjar, &forjar_expected)
            .map_err(|e| format!("UNMEASURED: {e}"))?;
    merge_graph(&mut graph, &forjar_graph);

    let ci_graph = ci_step_extract::extract(root, wf_expected.as_deref())?;
    merge_graph(&mut graph, &ci_graph);

    let stats = GateGraphStats {
        gate_contract_files: gate_expected.len(),
        forjar_files: forjar_expected.len(),
        total_triples: graph.len(),
    };
    Ok((graph, stats))
}
