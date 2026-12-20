//! PV-AXM-02a: Deterministic RDF/N-Triples extractor and workspace baseline checker for `pv axioms`.
use crate::axioms::{compute_axiom_set_sha256, AxiomEntry, AxiomScanResult, AxiomScanner};
use crate::ontology::rdf::{Graph, Term, ONT_BASE, RDF_TYPE};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
/// Vocabulary IRI under `https://ont.paiml.dev/v1alpha1/axiom/<name>`.
#[must_use]
#[rustfmt::skip]
pub fn axiom(name: &str) -> String { format!("{ONT_BASE}axiom/{name}") }
/// Canonical line-number-free key `(crate, rel_path, symbol, kind)` for baseline ratchets.
#[must_use]
#[rustfmt::skip]
pub fn canonical_axiom_key(e: &AxiomEntry) -> String {
    if e.key.kind == crate::axioms::AxiomKind::TrustedAttr { format!("{}\t{}\t{}\t{}\t{}", e.key.crate_name, e.key.rel_path, e.key.symbol, e.key.kind.as_str(), e.detail.replace(['\n', '\r', '\t'], " ")) }
    else { format!("{}\t{}\t{}\t{}", e.key.crate_name, e.key.rel_path, e.key.symbol, e.key.kind.as_str()) }
}
#[rustfmt::skip]
fn entry_iri(e: &AxiomEntry, occ: usize) -> String { let mut h = Sha256::new(); h.update(canonical_axiom_key(e).as_bytes()); h.update(b"\0"); h.update((e.detail.len() as u64).to_le_bytes()); h.update(e.detail.as_bytes()); h.update(b"\0"); h.update((occ as u64).to_le_bytes()); format!("{ONT_BASE}axiom/entry/{:x}", h.finalize()) }
/// Convert an [`AxiomScanResult`] into a deterministic, zero-blank-node RDF [`Graph`].
#[must_use]
#[rustfmt::skip]
pub fn extract_axioms_graph(scan: &AxiomScanResult) -> Graph {
    let mut g = Graph::new(); let set_iri = format!("{ONT_BASE}axiom/set/{}", scan.axiom_set_sha256);
    g.insert(&set_iri, RDF_TYPE, Term::iri(axiom("AxiomSet"))); g.insert(&set_iri, axiom("sha256"), Term::string(&scan.axiom_set_sha256));
    g.insert(&set_iri, axiom("filesScanned"), Term::integer(scan.files_scanned as u64)); g.insert(&set_iri, axiom("entryCount"), Term::integer(scan.entries.len() as u64));
    let mut sorted: Vec<&AxiomEntry> = scan.entries.iter().collect();
    sorted.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| a.detail.cmp(&b.detail)).then_with(|| a.has_safety_comment.cmp(&b.has_safety_comment)));
    let mut seen: BTreeMap<(String, String), usize> = BTreeMap::new();
    for e in sorted {
        let occ = *seen.entry((canonical_axiom_key(e), e.detail.clone())).and_modify(|c| *c += 1).or_insert(1);
        let node = entry_iri(e, occ);
        g.insert(&set_iri, axiom("hasEntry"), Term::iri(&node)); g.insert(&node, RDF_TYPE, Term::iri(axiom("AxiomEntry")));
        g.insert(&node, axiom("crate"), Term::string(&e.key.crate_name)); g.insert(&node, axiom("relPath"), Term::string(&e.key.rel_path));
        g.insert(&node, axiom("symbol"), Term::string(&e.key.symbol)); g.insert(&node, axiom("kind"), Term::string(e.key.kind.as_str()));
        if let Some(safe) = e.has_safety_comment { g.insert(&node, axiom("hasSafetyComment"), Term::boolean(safe)); }
        if !e.detail.is_empty() { g.insert(&node, axiom("detail"), Term::string(&e.detail)); }
    }
    g
}
/// Scan all workspace crates under `workspace_root` (`crates/*` or single-crate root).
/// Returns `(merged_scan, crates_scanned)`; callers enforce anti-vacuity when `crates_scanned == 0`.
#[rustfmt::skip]
pub fn scan_workspace_axioms(workspace_root: &Path) -> Result<(AxiomScanResult, usize), String> {
    if !workspace_root.is_dir() { return Err(format!("workspace root is not a directory: {}", workspace_root.display())); }
    let mut crate_dirs = Vec::new();
    let crates_sub = workspace_root.join("crates");
    if crates_sub.is_dir() {
        for ent in std::fs::read_dir(&crates_sub).map_err(|e| format!("read_dir crates: {e}"))? {
            let p = ent.map_err(|e| format!("crates entry: {e}"))?.path();
            if p.is_dir() && p.join("Cargo.toml").is_file() { crate_dirs.push(p); }
        }
    } else if workspace_root.join("Cargo.toml").is_file() { crate_dirs.push(workspace_root.to_path_buf()); }
    crate_dirs.sort();
    let (mut all_entries, mut files_scanned) = (Vec::new(), 0usize);
    for dir in &crate_dirs {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("crate");
        let res = AxiomScanner::scan_crate_dir(name, dir)?;
        files_scanned += res.files_scanned; all_entries.extend(res.entries);
    }
    all_entries.sort();
    let axiom_set_sha256 = compute_axiom_set_sha256(&all_entries);
    Ok((AxiomScanResult { entries: all_entries, axiom_set_sha256, files_scanned }, crate_dirs.len()))
}
/// Parse a shrink-only keyed baseline file (ignoring blank lines and `#` comments).
#[must_use]
#[rustfmt::skip]
pub fn parse_axiom_baseline(raw: &str) -> BTreeSet<String> { raw.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect() }
/// Expand `scan.entries` into occurrence-indexed keys (`base`, `base#2`, ...) so a 3rd unsafe in a fn fails `--check`.
#[must_use]
#[rustfmt::skip]
pub fn canonical_axiom_keys(scan: &AxiomScanResult) -> Vec<String> {
    let mut c: BTreeMap<String, usize> = BTreeMap::new();
    let mut out: Vec<String> = scan.entries.iter().map(|e| { let b = canonical_axiom_key(e); let n = c.entry(b.clone()).and_modify(|x| *x += 1).or_insert(1); if *n == 1 { b } else { format!("{b}#{n}") } }).collect();
    out.sort(); out
}
/// Return sorted occurrence-indexed keys present in `scan` that are NOT in `baseline`.
#[must_use]
#[rustfmt::skip]
pub fn diff_unledgered_axioms(scan: &AxiomScanResult, baseline: &BTreeSet<String>) -> Vec<String> { canonical_axiom_keys(scan).into_iter().filter(|k| !baseline.contains(k)).collect() }
#[cfg(test)]
#[path = "axioms_tests.rs"]
mod tests;
