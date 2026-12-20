//! `pv axioms [--write | --check] --workspace .` (PV-AXM-02a).
//! Exit codes: `0` pass, `1` new unledgered axiom or IO error, `2` anti-vacuity (0 crates scanned).

use std::path::Path;

use provable_contracts::ontology::extract::axioms::{
    diff_unledgered_axioms, extract_axioms_graph, parse_axiom_baseline, scan_workspace_axioms,
};

use crate::contract_walk::ZeroContracts;

/// Run `pv axioms` across `workspace`, writing N-Triples on `--write` and checking baseline on `--check`.
pub fn run(
    workspace: &Path,
    write: bool,
    check: bool,
    output: &Path,
    baseline: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let (scan, crates) = scan_workspace_axioms(workspace)?;
    if crates == 0 {
        return Err(Box::new(ZeroContracts {
            path: workspace.to_path_buf(),
            filter: Some("crates".to_string()),
        }));
    }
    if write {
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let nt = extract_axioms_graph(&scan).to_ntriples();
        std::fs::write(output, nt)?;
    }
    if check {
        let raw = std::fs::read_to_string(baseline)
            .map_err(|e| format!("read baseline {}: {e}", baseline.display()))?;
        let base = parse_axiom_baseline(&raw);
        let unledgered = diff_unledgered_axioms(&scan, &base);
        if !unledgered.is_empty() {
            return Err(format!(
                "{} unledgered axiom(s) not in {}:\n{}",
                unledgered.len(),
                baseline.display(),
                unledgered.join("\n")
            )
            .into());
        }
    }
    println!(
        "axioms: crates={crates} files={} entries={} sha256={}",
        scan.files_scanned,
        scan.entries.len(),
        scan.axiom_set_sha256
    );
    Ok(())
}

#[cfg(test)]
#[path = "axioms_tests.rs"]
mod tests;
