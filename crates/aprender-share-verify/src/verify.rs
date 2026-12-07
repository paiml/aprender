use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use provable_contracts::binding::{parse_binding, BindingRegistry};
use provable_contracts::error::Severity;
use provable_contracts::lint::sigma_gate::{run_sigma_gate_with, SigmaOutcome};
use provable_contracts::ontology::rdf::ont;
use provable_contracts::ontology::shapes::{
    parse_shapes_str, validate_shapes_strict, Severity as ShapeSeverity, StrictShapeReport,
};
use provable_contracts::ontology::sigma::Sigma;
use provable_contracts::proof_status::contract_proof_status_in;
use provable_contracts::schema::{parse_contract_str, validate_contract, Contract};

use crate::bundle::{
    check_apr_bytes, check_wasm_bytes, check_zero_js_and_scripts, load_bundle_assets, BundleAssets,
};
use crate::lcov::{parse_lcov, LcovSummary};
use crate::manifest::{
    contains_banned_proven_word, find_satd, has_ext, is_lower_hex, is_safe_rel_path,
    resolve_bundle_layout, BundleKind, BundleLayout, VerifyManifest,
};
use crate::notebook::{verify_notebook_bytes, NotebookCellInfo};
use crate::rdf::extract_bundle_rdf;
use crate::scoring::{
    score_size_budget, Attestation, ComplianceReport, GateId, GateRecord, Grade, ScoreBreakdown,
};

const CANONICAL_SHARE_SIGMA_YAML: &str = r#"schema: ont-sigma-v1
concepts:
  Bundle: {doc: "a self-contained shareable verification bundle"}
  Contract: {doc: "a pv contract file"}
  Asset: {doc: "a verified file shipped by a shareable bundle"}
  NotebookCell: {doc: "an executed code cell inside a Jupyter notebook bundle"}
  Code: {doc: "a Rust item implementing a contract equation"}
  Test: {doc: "a falsification test for a contract"}
  Proof: {doc: "a Kani harness or Lean theorem discharging an obligation"}
  Model: {doc: "a serialized model weight artifact (.apr)"}
  Simulation: {doc: "a deterministic simulation bundle"}
  Wasm: {doc: "a WebAssembly application bundle"}
  Notebook: {doc: "an electronic notebook bundle"}
roles:
  binds: {domain: Contract, range: Code, doc: "the contract governs this code"}
  falsified_by: {domain: Contract, range: Test, doc: "the test that would refute the contract"}
  proved_by: {domain: Contract, range: Proof, doc: "the harness or theorem discharging it"}
  refines: {domain: Contract, range: Contract, doc: "a stricter contract over the same subject"}
  depends_on: {domain: Contract, range: Contract, doc: "this contract assumes that one"}
symbols:
  - {name: "∀", kind: operator, doc: "for all"}
  - {name: "∃", kind: operator, doc: "there exists"}
  - {name: "∧", kind: operator, doc: "and"}
  - {name: "∨", kind: operator, doc: "or"}
  - {name: "¬", kind: operator, doc: "not"}
  - {name: "⇒", kind: operator, doc: "implies"}
  - {name: "⟹", kind: operator, doc: "implies (long)"}
  - {name: "→", kind: operator, doc: "maps to"}
  - {name: "≡", kind: operator, doc: "identical to"}
  - {name: "≈", kind: operator, doc: "approximately equal"}
  - {name: "≠", kind: operator, doc: "not equal"}
  - {name: "≥", kind: operator, doc: "greater or equal"}
  - {name: "≤", kind: operator, doc: "less or equal"}
  - {name: "∈", kind: operator, doc: "member of"}
  - {name: "∉", kind: operator, doc: "not a member of"}
  - {name: "⊆", kind: operator, doc: "subset of"}
  - {name: "∪", kind: operator, doc: "union"}
  - {name: "∩", kind: operator, doc: "intersection"}
  - {name: "∅", kind: constant, doc: "the empty set"}
  - {name: "·", kind: operator, doc: "product"}
  - {name: "×", kind: operator, doc: "multiplication"}
  - {name: "‖", kind: operator, doc: "norm"}
  - {name: "Σ", kind: operator, doc: "sum"}
  - {name: "ε", kind: constant, doc: "tolerance"}
  - {name: "=", kind: operator, doc: "equality"}
  - {name: len, kind: function, doc: "length"}
  - {name: shape, kind: function, doc: "shape"}
  - {name: isFinite, kind: predicate, doc: "finite scalar"}
  - {name: isNaN, kind: predicate, doc: "NaN check"}
  - {name: modifies, kind: predicate, doc: "frame writes"}
  - {name: preserves, kind: predicate, doc: "frame preserves"}
  - {name: max, kind: function, doc: "maximum"}
  - {name: min, kind: function, doc: "minimum"}
  - {name: abs, kind: function, doc: "absolute value"}
  - {name: exp, kind: function, doc: "exponential"}
  - {name: log, kind: function, doc: "logarithm"}
  - {name: sqrt, kind: function, doc: "square root"}
  - {name: sum, kind: function, doc: "sum"}
  - {name: mod, kind: operator, doc: "modulo"}
entity_types:
  - {name: pv-contract, extractor: pv_contract, implemented: true}
  - {name: simulation, extractor: pv_contract, implemented: true}
  - {name: wasm, extractor: pv_contract, implemented: true}
  - {name: model, extractor: pv_contract, implemented: true}
  - {name: notebook, extractor: pv_contract, implemented: true}
extractors:
  - {name: pv_contract, reader: ontology/extract/pv_contract.rs, implemented: true}
entity_type_target_class:
  pv-contract: ont:Contract
  simulation: ont:Bundle
  wasm: ont:Bundle
  model: ont:Bundle
  notebook: ont:Bundle
readers:
  concepts: ontology/sigma.rs
  roles: lint/sigma_gate.rs
  symbols: lint/sigma_symbols.rs
  entity_types: lint/sigma_gate.rs
  extractors: ontology/sigma.rs
  entity_type_target_class: ontology/shapes.rs
"#;

/// Verification options for [`verify_bundle`].
#[derive(Debug, Clone, Default)]
pub struct VerifyOptions {
    pub strict: bool,
    pub lcov_path: Option<PathBuf>,
    pub binding_path: Option<PathBuf>,
    pub lean_root: Option<PathBuf>,
}

fn read_regular_file_string(path: &Path, label: &str) -> Result<String, String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("missing {label} `{}`: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "symlink forbidden for {label} `{}`",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "{label} `{}` must be a regular file",
            path.display()
        ));
    }
    std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {label} `{}`: {e}", path.display()))
}

/// Load on-disk `ontology.yaml` if present beside the bundle, otherwise return embedded canonical Sigma.
///
/// # Errors
///
/// Returns `Err` if on-disk `ontology.yaml` is a symlink, cannot be read/parsed, or fails `Sigma::check_integrity()`.
pub fn load_bundle_sigma(ontology_path: Option<&Path>) -> Result<Sigma, String> {
    let raw = match ontology_path {
        Some(path) => read_regular_file_string(path, "ontology")?,
        None => CANONICAL_SHARE_SIGMA_YAML.to_string(),
    };
    let sigma = Sigma::from_yaml(&raw).map_err(|e| format!("invalid ontology.yaml: {e}"))?;
    if let Err(e) = sigma.check_integrity() {
        return Err(format!("Sigma integrity failure: {e}"));
    }
    Ok(sigma)
}

fn hard_fail_report(slug: &str, options: &VerifyOptions, err: String) -> ComplianceReport {
    ComplianceReport {
        slug: slug.to_string(),
        comply_passed: false,
        grade: Grade::F,
        score: 0,
        proof_tier: "L1".to_string(),
        strict: options.strict,
        coverage_verified: false,
        coverage_percent_x100: None,
        rubric: ScoreBreakdown::zero(),
        gates: vec![
            GateRecord::fail(GateId::G1PvContract, vec![err]),
            GateRecord::fail(
                GateId::G2ShaclGraph,
                vec!["skipped due to unreadable bundle".to_string()],
            ),
            GateRecord::fail(
                GateId::G3WasmNotebookZeroJs,
                vec!["skipped due to unreadable bundle".to_string()],
            ),
            GateRecord::fail(
                GateId::G4ArtifactIntegrity,
                vec!["skipped due to unreadable bundle".to_string()],
            ),
            GateRecord::fail(
                GateId::G5QualityAndCoverage,
                vec!["skipped due to unreadable bundle".to_string()],
            ),
        ],
        attestation: None,
    }
}

fn evaluate_sigma_outcome(outcome: SigmaOutcome, findings: &mut Vec<String>) {
    match outcome {
        SigmaOutcome::Ran {
            result,
            findings: sf,
        } => {
            if !result.passed {
                for f in sf {
                    findings.push(format!("{}: {}", f.rule_id, f.message));
                }
            }
        }
        SigmaOutcome::NoSigma => {
            findings.push("Sigma gate did not run (missing ontology)".to_string());
        }
        SigmaOutcome::Malformed(e) => {
            findings.push(format!("Sigma integrity failure: {e}"));
        }
    }
}

fn check_g1_contract(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
    binding: Option<&BindingRegistry>,
    binding_err: Option<&str>,
    lean_root: Option<&Path>,
) -> (GateRecord, Option<(Contract, String, String)>) {
    let raw = match read_regular_file_string(&layout.contract_path, "contract") {
        Ok(s) => s,
        Err(e) => {
            return (GateRecord::fail(GateId::G1PvContract, vec![e]), None);
        }
    };
    let contract = match parse_contract_str(&raw) {
        Ok(c) => c,
        Err(e) => {
            return (
                GateRecord::fail(
                    GateId::G1PvContract,
                    vec![format!("invalid contract.yaml: {e}")],
                ),
                None,
            );
        }
    };

    let mut findings = Vec::new();
    if let Some(err) = binding_err {
        findings.push(err.to_string());
    }
    for v in validate_contract(&contract) {
        if v.severity == Severity::Error {
            findings.push(format!("{}: {}", v.rule, v.message));
        }
    }
    if contract.equations.is_empty() {
        findings.push("contract.yaml must declare at least 1 equation".to_string());
    }
    if contract.proof_obligations.is_empty() {
        findings.push("contract.yaml must declare at least 1 proof_obligation".to_string());
    }
    if contract.falsification_tests.is_empty() {
        findings.push("contract.yaml must declare at least 1 falsification_test".to_string());
    }

    match load_bundle_sigma(layout.ontology_path.as_deref()) {
        Ok(sigma) => {
            let outcome =
                run_sigma_gate_with(&sigma, &[(&manifest.slug, &layout.contract_path, &raw)]);
            evaluate_sigma_outcome(outcome, &mut findings);
        }
        Err(e) => findings.push(e),
    }

    let proof_tier = contract_proof_status_in(&manifest.slug, &contract, binding, lean_root)
        .proof_level
        .to_string();
    let gate = if findings.is_empty() {
        GateRecord::pass(GateId::G1PvContract)
    } else {
        GateRecord::fail(GateId::G1PvContract, findings)
    };
    (gate, Some((contract, raw, proof_tier)))
}

fn required_shacl_classes(kind: BundleKind) -> &'static [&'static str] {
    match kind {
        BundleKind::Notebook => &["Bundle", "Contract", "Asset", "NotebookCell"],
        BundleKind::Simulation | BundleKind::Model | BundleKind::Wasm => {
            &["Bundle", "Contract", "Asset"]
        }
    }
}

fn evaluate_shacl_report(
    manifest: &VerifyManifest,
    graph: &provable_contracts::ontology::rdf::Graph,
    shapes: &[provable_contracts::ontology::shapes::NodeShape],
) -> (GateRecord, Option<StrictShapeReport>) {
    let Ok(strict_rep) = validate_shapes_strict(graph, shapes) else {
        return (
            GateRecord::fail(GateId::G2ShaclGraph, vec!["no shapes declared".to_string()]),
            None,
        );
    };

    let mut findings = Vec::new();
    for vr in &strict_rep.report.results {
        if vr.severity == ShapeSeverity::Violation {
            findings.push(format!(
                "SHACL {} [{}] at {}: {}",
                vr.shape, vr.component, vr.focus, vr.message
            ));
        }
    }
    for id in &strict_rep.allow_empty_shapes {
        findings.push(format!("shape `{id}` uses forbidden `allowEmpty`"));
    }
    for id in &strict_rep.empty_shapes {
        findings.push(format!("shape `{id}` judged 0 focus nodes (vacuous)"));
    }
    for id in &strict_rep.vacuous_shapes {
        findings.push(format!("shape `{id}` declares 0 constraints (vacuous)"));
    }
    for id in &strict_rep.unresolved_uses {
        findings.push(format!("shape `{id}` uses unsupported `resolves:`"));
    }
    for iri in &strict_rep.unnameable {
        findings.push(format!("unnameable RDF IRI `{iri}`"));
    }
    for cls in required_shacl_classes(manifest.kind) {
        let iri = ont(cls);
        if strict_rep.judged_by_class.get(&iri).copied().unwrap_or(0) == 0 {
            findings.push(format!("required targetClass `ont:{cls}` judged 0 nodes"));
        }
    }

    let gate = if findings.is_empty() {
        GateRecord::pass(GateId::G2ShaclGraph)
    } else {
        GateRecord::fail(GateId::G2ShaclGraph, findings)
    };
    (gate, Some(strict_rep))
}

fn check_g2_shacl(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
    contract: &Contract,
    proof_tier: &str,
    assets: Option<&BundleAssets>,
    notebook_cells: &[NotebookCellInfo],
) -> (GateRecord, Option<(StrictShapeReport, String)>) {
    let raw = match read_regular_file_string(&layout.shapes_path, "shapes") {
        Ok(s) => s,
        Err(e) => {
            return (GateRecord::fail(GateId::G2ShaclGraph, vec![e]), None);
        }
    };
    let shapes = match parse_shapes_str(&manifest.slug, &raw) {
        Ok(s) => s,
        Err(e) => {
            return (
                GateRecord::fail(
                    GateId::G2ShaclGraph,
                    vec![format!("invalid shapes.yaml: {e}")],
                ),
                None,
            );
        }
    };

    let (measured, asset_sizes): (u64, BTreeMap<String, usize>) = match assets {
        Some(a) => (
            a.measured_gzip_bytes,
            a.files.iter().map(|(k, v)| (k.clone(), v.len())).collect(),
        ),
        None => (0, BTreeMap::new()),
    };
    let graph = extract_bundle_rdf(
        manifest,
        contract,
        proof_tier,
        measured,
        &asset_sizes,
        notebook_cells,
    );

    let (gate, strict_opt) = evaluate_shacl_report(manifest, &graph, &shapes);
    (gate, strict_opt.map(|rep| (rep, raw)))
}

fn check_g3_runtime_safety(
    manifest: &VerifyManifest,
    assets: &BundleAssets,
) -> (GateRecord, Vec<NotebookCellInfo>) {
    let mut findings = Vec::new();
    if let Err(e) = check_zero_js_and_scripts(manifest, assets) {
        findings.push(e);
    }

    let mut wasm_count = 0usize;
    let mut nb_count = 0usize;
    let mut all_cells = Vec::new();

    for (path, bytes) in &assets.files {
        if has_ext(path, "wasm") {
            wasm_count += 1;
            if let Err(e) = check_wasm_bytes(bytes, manifest.no_panic) {
                findings.push(format!("{path}: {e}"));
            }
        } else if has_ext(path, "ipynb") {
            nb_count += 1;
            match verify_notebook_bytes(bytes) {
                Ok(insp) => {
                    if insp.canonical_output_sha256 != manifest.replay_hash {
                        findings.push(format!(
                            "{path}: canonical output SHA-256 `{}` does not match VERIFY.toml `replay_hash` `{}`",
                            insp.canonical_output_sha256, manifest.replay_hash
                        ));
                    }
                    // `index` is per-notebook; re-key bundle-wide so RDF cell IRIs stay distinct.
                    for mut cell in insp.cells {
                        cell.index = all_cells.len();
                        all_cells.push(cell);
                    }
                }
                Err(e) => findings.push(format!("{path}: {e}")),
            }
        }
    }

    if matches!(manifest.kind, BundleKind::Wasm | BundleKind::Simulation) && wasm_count == 0 {
        findings.push(format!(
            "kind `{}` requires at least 1 verified `.wasm` binary",
            manifest.kind
        ));
    }
    if manifest.kind == BundleKind::Notebook && nb_count == 0 {
        findings.push("kind `notebook` requires at least 1 `.ipynb` notebook".to_string());
    }

    let gate = if findings.is_empty() {
        GateRecord::pass(GateId::G3WasmNotebookZeroJs)
    } else {
        GateRecord::fail(GateId::G3WasmNotebookZeroJs, findings)
    };
    (gate, all_cells)
}

fn check_contract_proven_ban(c: &Contract, findings: &mut Vec<String>) {
    if contains_banned_proven_word(&c.metadata.description) {
        findings.push("contract metadata.description contains forbidden word `proven`".to_string());
    }
    for ob in &c.proof_obligations {
        if contains_banned_proven_word(&ob.property) {
            findings.push(format!(
                "proof_obligation `{}` contains forbidden word `proven`",
                ob.property
            ));
        }
    }
    for ft in &c.falsification_tests {
        if contains_banned_proven_word(&ft.rule) || contains_banned_proven_word(&ft.prediction) {
            findings.push(format!(
                "falsification_test `{}` contains forbidden word `proven`",
                ft.id
            ));
        }
    }
}

fn check_human_proven_ban(
    manifest: &VerifyManifest,
    contract: Option<&Contract>,
    assets: &BundleAssets,
    findings: &mut Vec<String>,
) {
    for (label, text) in [
        ("VERIFY.toml title", manifest.title.as_str()),
        ("VERIFY.toml summary", manifest.summary.as_str()),
    ] {
        if contains_banned_proven_word(text) {
            findings.push(format!("{label} contains forbidden word `proven`"));
        }
    }
    if let Some(c) = contract {
        check_contract_proven_ban(c, findings);
    }
    for (path, bytes) in &assets.files {
        if (has_ext(path, "html") || has_ext(path, "htm") || has_ext(path, "xhtml"))
            && std::str::from_utf8(bytes).is_ok_and(contains_banned_proven_word)
        {
            findings.push(format!("HTML `{path}` contains forbidden word `proven`"));
        }
    }
}

fn validate_manifest_scalars(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
    findings: &mut Vec<String>,
) {
    if let Err(e) = crate::badge::validate_badge_slug(&manifest.slug) {
        findings.push(e);
    }
    if manifest.version.trim().is_empty() {
        findings.push("VERIFY.toml `version` must be non-empty".to_string());
    }
    if !is_lower_hex(&manifest.rev, 40) {
        findings.push("VERIFY.toml `rev` must be lowercase 40-hex commit SHA".to_string());
    }
    if let Some(ref ash) = manifest.archive_sha256 {
        if !is_lower_hex(ash, 64) {
            findings.push("VERIFY.toml `archive_sha256` must be lowercase 64-hex".to_string());
        }
    }
    if manifest.assets.is_empty() {
        findings.push("VERIFY.toml `assets` must not be empty".to_string());
    }
    for (path, sha) in &manifest.assets {
        if !is_safe_rel_path(path) || !is_lower_hex(sha, 64) {
            findings.push(format!(
                "invalid asset declaration `{path}`: must be relative path + lowercase 64-hex sha256"
            ));
        }
    }
    if manifest.max_gzip_bytes == 0 || !is_lower_hex(&manifest.replay_hash, 64) {
        findings
            .push("VERIFY.toml `max_gzip_bytes` must be > 0 and `replay_hash` 64-hex".to_string());
    }
    if manifest.title.trim().is_empty() || manifest.summary.trim().is_empty() {
        findings.push("VERIFY.toml `title` and `summary` must be non-empty".to_string());
    }
    if !manifest.canonical_url.starts_with("https://")
        && !manifest.canonical_url.starts_with("http://")
    {
        findings.push("VERIFY.toml `canonical_url` must start with http(s)://".to_string());
    }
    if !manifest.og_image.starts_with("https://")
        && !manifest.og_image.starts_with("http://")
        && !manifest.assets.contains_key(&manifest.og_image)
    {
        let og_ok =
            crate::bundle::ensure_no_symlink_components(&layout.root_dir, &manifest.og_image)
                .is_ok_and(|(_, m)| m.is_file());
        if !og_ok {
            findings.push(format!(
                "VERIFY.toml `og_image` `{}` does not resolve cleanly",
                manifest.og_image
            ));
        }
    }
}

fn check_g4_artifact_integrity(
    layout: &BundleLayout,
    manifest: &VerifyManifest,
    contract: Option<&Contract>,
    loaded_assets: &Result<BundleAssets, String>,
) -> GateRecord {
    let mut findings = Vec::new();
    validate_manifest_scalars(layout, manifest, &mut findings);

    let assets = match loaded_assets {
        Ok(a) => a,
        Err(e) => {
            findings.push(e.clone());
            return GateRecord::fail(GateId::G4ArtifactIntegrity, findings);
        }
    };

    if assets.measured_gzip_bytes > manifest.max_gzip_bytes {
        findings.push(format!(
            "measured gzip size {} B exceeds max_gzip_bytes {} B",
            assets.measured_gzip_bytes, manifest.max_gzip_bytes
        ));
    }

    let mut apr_count = 0usize;
    for (path, bytes) in &assets.files {
        if has_ext(path, "apr") {
            apr_count += 1;
            if let Err(e) = check_apr_bytes(bytes) {
                findings.push(format!("{path}: {e}"));
            }
        }
    }
    if manifest.kind == BundleKind::Model && apr_count == 0 {
        findings.push("kind `model` requires at least 1 verified `.apr` artifact".to_string());
    }

    check_human_proven_ban(manifest, contract, assets, &mut findings);

    if findings.is_empty() {
        GateRecord::pass(GateId::G4ArtifactIntegrity)
    } else {
        GateRecord::fail(GateId::G4ArtifactIntegrity, findings)
    }
}

fn collect_satd_findings(
    manifest_raw: &str,
    contract_raw: Option<&str>,
    shapes_raw: Option<&str>,
    assets: Option<&BundleAssets>,
    findings: &mut Vec<String>,
) {
    for (label, text) in [
        ("VERIFY.toml", Some(manifest_raw)),
        ("contract.yaml", contract_raw),
        ("shapes.yaml", shapes_raw),
    ] {
        if let Some(tok) = text.and_then(find_satd) {
            findings.push(format!("{label} contains SATD marker `{tok}`"));
        }
    }
    let Some(a) = assets else {
        return;
    };
    for (path, bytes) in &a.files {
        if path.ends_with("_web.js") || path.ends_with("_web_bg.js") {
            continue;
        }
        if let Some(tok) = std::str::from_utf8(bytes).ok().and_then(find_satd) {
            findings.push(format!("{path} contains SATD marker `{tok}`"));
        }
    }
}

fn evaluate_lcov_option(options: &VerifyOptions, findings: &mut Vec<String>) -> CoverageOutcome {
    let Some(path) = options.lcov_path.as_deref() else {
        if options.strict {
            findings.push(
                "--strict requires `--lcov <lcov.info>` proving 100.00% line coverage".to_string(),
            );
        }
        return CoverageOutcome::default();
    };
    let text = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            findings.push(format!(
                "invalid or unreadable LCOV `{}`: {e}",
                path.display()
            ));
            return CoverageOutcome::default();
        }
    };
    let summary = match parse_lcov(&text) {
        Ok(s) => s,
        Err(e) => {
            findings.push(format!(
                "invalid or unreadable LCOV `{}`: {e}",
                path.display()
            ));
            return CoverageOutcome::default();
        }
    };
    let percent_x100 = Some(summary.percent_x100());
    if LcovSummary::is_100_percent(summary) {
        return CoverageOutcome {
            points: 20,
            verified: true,
            percent_x100,
        };
    }
    let points = u8::try_from((summary.covered_lines.saturating_mul(19)) / summary.total_lines)
        .unwrap_or(19)
        .min(19);
    if options.strict {
        findings.push(format!(
            "--strict requires 100.00% LCOV line coverage (got {}/{} lines)",
            summary.covered_lines, summary.total_lines
        ));
    }
    CoverageOutcome {
        points,
        verified: false,
        percent_x100,
    }
}

fn check_g5_quality_and_coverage(
    manifest_raw: &str,
    contract_raw: Option<&str>,
    shapes_raw: Option<&str>,
    assets: Option<&BundleAssets>,
    options: &VerifyOptions,
) -> (GateRecord, CoverageOutcome) {
    let mut findings = Vec::new();
    collect_satd_findings(
        manifest_raw,
        contract_raw,
        shapes_raw,
        assets,
        &mut findings,
    );
    let cov = evaluate_lcov_option(options, &mut findings);
    let gate = if findings.is_empty() {
        GateRecord::pass(GateId::G5QualityAndCoverage)
    } else {
        GateRecord::fail(GateId::G5QualityAndCoverage, findings)
    };
    (gate, cov)
}

#[derive(Debug, Clone, Copy, Default)]
struct CoverageOutcome {
    points: u8,
    verified: bool,
    percent_x100: Option<u64>,
}

fn score_shareability(manifest: &VerifyManifest, assets: Option<&BundleAssets>) -> u8 {
    let url_pts = if manifest.canonical_url.starts_with("https://") {
        2
    } else {
        1
    };
    let html_ok = assets.is_none_or(|a| {
        a.files.iter().all(|(p, bytes)| {
            if !has_ext(p, "html") && !has_ext(p, "htm") {
                return true;
            }
            std::str::from_utf8(bytes).is_ok_and(|s| {
                let low = s.to_ascii_lowercase();
                low.contains("lang=") && low.contains("<title>")
            })
        })
    });
    // Remaining 6 pts reflect validated og_image + non-empty clean title/summary + 40-hex rev/version in G4.
    6 + url_pts + if html_ok { 2 } else { 0 }
}

fn build_compliance_report(
    manifest: VerifyManifest,
    options: &VerifyOptions,
    gates: Vec<GateRecord>,
    proof_tier: String,
    shacl_warns: u8,
    cov: CoverageOutcome,
    assets_opt: Option<&BundleAssets>,
) -> ComplianceReport {
    let comply_passed = gates.iter().all(|g| g.passed);
    let measured_gzip = assets_opt.map_or(0, |a| a.measured_gzip_bytes);

    let rubric = if comply_passed {
        let pv_shacl = 30u8.saturating_sub(shacl_warns);
        let runtime_safety = 25u8;
        let size_budget = score_size_budget(measured_gzip, manifest.max_gzip_bytes, true);
        let shareability = score_shareability(&manifest, assets_opt);
        let total = pv_shacl + runtime_safety + cov.points + size_budget + shareability;
        ScoreBreakdown {
            pv_shacl,
            runtime_safety,
            coverage: cov.points,
            size_budget,
            shareability,
            total,
        }
    } else {
        ScoreBreakdown::zero()
    };

    let grade = Grade::from_score(rubric.total, comply_passed, cov.verified);
    let attestation = Attestation {
        schema: "apr-share-attestation/v1".to_string(),
        slug: manifest.slug.clone(),
        kind: manifest.kind.to_string(),
        version: manifest.version.clone(),
        rev: manifest.rev.clone(),
        comply: if comply_passed { "PASS" } else { "FAIL" }.to_string(),
        grade,
        score: rubric.total,
        proof_tier: proof_tier.clone(),
        coverage_verified: cov.verified,
        coverage_percent_x100: cov.percent_x100,
        measured_gzip_bytes: measured_gzip,
        max_gzip_bytes: manifest.max_gzip_bytes,
        rubric: rubric.as_btreemap(),
        gates: gates.clone(),
        assets: manifest.assets,
        attestation_sha256: None,
    }
    .try_seal()
    .ok();

    ComplianceReport {
        slug: manifest.slug,
        comply_passed,
        grade,
        score: rubric.total,
        proof_tier,
        strict: options.strict,
        coverage_verified: cov.verified,
        coverage_percent_x100: cov.percent_x100,
        rubric,
        gates,
        attestation,
    }
}

/// Verify a shareable bundle (unpacked directory, `VERIFY.toml`, or `<slug>.verify.toml`),
/// returning a deterministic [`ComplianceReport`] and canonical [`Attestation`].
#[must_use]
pub fn verify_bundle(target: &Path, options: &VerifyOptions) -> ComplianceReport {
    let layout = match resolve_bundle_layout(target) {
        Ok(l) => l,
        Err(e) => return hard_fail_report("unknown", options, e),
    };
    let manifest_raw = match read_regular_file_string(&layout.manifest_path, "manifest") {
        Ok(s) => s,
        Err(e) => return hard_fail_report("unknown", options, e),
    };
    let manifest: VerifyManifest = match toml::from_str(&manifest_raw) {
        Ok(m) => m,
        Err(e) => return hard_fail_report("unknown", options, format!("invalid VERIFY.toml: {e}")),
    };

    let (binding, binding_err) = match options.binding_path.as_deref() {
        Some(p) => match parse_binding(p) {
            Ok(reg) => (Some(reg), None),
            Err(e) => (
                None,
                Some(format!("invalid binding `{}`: {e}", p.display())),
            ),
        },
        None => (None, None),
    };

    let (g1, contract_opt) = check_g1_contract(
        &layout,
        &manifest,
        binding.as_ref(),
        binding_err.as_deref(),
        options.lean_root.as_deref(),
    );
    let loaded_assets = load_bundle_assets(&layout, &manifest);
    let assets_opt = loaded_assets.as_ref().ok();

    let (g3, notebook_cells) = match assets_opt {
        Some(a) => check_g3_runtime_safety(&manifest, a),
        None => (
            GateRecord::fail(
                GateId::G3WasmNotebookZeroJs,
                vec!["skipped due to unreadable bundle assets".to_string()],
            ),
            Vec::new(),
        ),
    };

    let contract_ref = contract_opt.as_ref().map(|(c, _, _)| c);
    let contract_raw_opt = contract_opt.as_ref().map(|(_, r, _)| r.as_str());
    let proof_tier = contract_opt
        .as_ref()
        .map_or_else(|| "L1".to_string(), |(_, _, t)| t.clone());

    let (g2, shape_opt) = match contract_ref {
        Some(contract) => check_g2_shacl(
            &layout,
            &manifest,
            contract,
            &proof_tier,
            assets_opt,
            &notebook_cells,
        ),
        None => (
            GateRecord::fail(
                GateId::G2ShaclGraph,
                vec!["skipped due to invalid or missing contract.yaml".to_string()],
            ),
            None,
        ),
    };

    let g4 = check_g4_artifact_integrity(&layout, &manifest, contract_ref, &loaded_assets);
    let shapes_raw_opt = shape_opt.as_ref().map(|(_, r)| r.as_str());
    let (g5, cov) = check_g5_quality_and_coverage(
        &manifest_raw,
        contract_raw_opt,
        shapes_raw_opt,
        assets_opt,
        options,
    );

    let shacl_warns = shape_opt.as_ref().map_or(0, |(sr, _)| {
        u8::try_from(sr.report.warnings().min(5)).unwrap_or(5)
    });

    build_compliance_report(
        manifest,
        options,
        vec![g1, g2, g3, g4, g5],
        proof_tier,
        shacl_warns,
        cov,
        assets_opt,
    )
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use flate2::write::GzEncoder;
    use flate2::Compression;
    use sha2::Digest as _;
    use tar::Builder;

    use super::*;
    use crate::badge::{check_svg_brand_safety, render_badge, BadgeInput, BadgeTheme};
    use crate::manifest::sha256_hex;
    use crate::notebook::canonical_notebook_output_sha256;
    use crate::scoring::verify_attestation_digest;

    const VALID_WASM: &[u8] = b"\0asm\x01\0\0\0\x01\x04\x01\x60\x00\x00";

    const VALID_CONTRACT_YAML: &str = r#"metadata:
  version: "1.0.0"
  kind: wasm
  description: "Shareable WASM verifier test bundle"
  references:
    - "APR-SHARE-VERIFY-001"
entity:
  type: wasm
equations:
  kernel_step:
    formula: "len(out) = len(x)"
    formal: "∀x: len(out) = len(x)"
proof_obligations:
  - type: bound
    property: "output slice bounded"
falsification_tests:
  - id: F-1
    rule: "bounded output"
    prediction: "output fits"
    test: "test_wasm"
    if_fails: "panic import or truncation"
"#;

    const VALID_SHAPES_YAML: &str = r#"shapes:
  - id: bundle-shape
    targetClass: ont:Bundle
    properties:
      - { path: ont:slug, minCount: 1 }
      - { path: ont:zeroJs, minCount: 1 }
  - id: contract-shape
    targetClass: ont:Contract
    properties:
      - { path: ont:id, minCount: 1 }
  - id: asset-shape
    targetClass: ont:Asset
    properties:
      - { path: ont:sha256, minCount: 1, pattern: "^[0-9a-f]{64}$" }
"#;

    fn make_manifest(
        slug: &str,
        kind: &str,
        assets: &[(&str, &[u8])],
        archive: Option<&str>,
        replay_hash: &str,
    ) -> String {
        let mut out = format!(
            "slug = \"{slug}\"\nkind = \"{kind}\"\nversion = \"1.0.0\"\nrev = \"{}\"\n",
            "a".repeat(40)
        );
        if let Some(arch) = archive {
            let _ = writeln!(out, "archive = \"{arch}\"");
        }
        let _ = writeln!(
            out,
            "max_gzip_bytes = 65536\nreplay_seed = 42\nreplay_hash = \"{replay_hash}\"\nzero_js = true\nno_panic = true\ntitle = \"Demo Sim\"\nsummary = \"Interactive physics simulation\"\ncanonical_url = \"https://example.org/{slug}\"\nog_image = \"https://example.org/{slug}.png\"\n\n[assets]"
        );
        for (name, data) in assets {
            let _ = writeln!(out, "\"{name}\" = \"{}\"", sha256_hex(data));
        }
        out
    }

    fn build_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let enc = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(enc);
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, *name, *data)
                .expect("append tar");
        }
        let enc = builder.into_inner().expect("tar finish");
        enc.finish().expect("gzip finish")
    }

    fn write_dir_bundle(dir: &Path, verify_toml: &str, contract: &str, shapes: &str) {
        std::fs::write(dir.join("VERIFY.toml"), verify_toml).expect("write verify");
        std::fs::write(dir.join("contract.yaml"), contract).expect("write contract");
        std::fs::write(dir.join("shapes.yaml"), shapes).expect("write shapes");
    }

    #[test]
    fn mutant_1_missing_core_files_and_bad_target_fails_jidoka() {
        assert!(!verify_bundle(Path::new("bad.yaml"), &VerifyOptions::default()).comply_passed);

        let tmp = tempfile::tempdir().expect("tmp");
        let rep1 = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!rep1.comply_passed);
        assert_eq!(rep1.grade, Grade::F);
        assert_eq!(rep1.score, 0);

        std::fs::write(tmp.path().join("VERIFY.toml"), "not valid toml ===[").expect("bad toml");
        assert!(!verify_bundle(tmp.path(), &VerifyOptions::default()).comply_passed);

        std::fs::write(
            tmp.path().join("VERIFY.toml"),
            make_manifest(
                "demo",
                "wasm",
                &[("sim.wasm", VALID_WASM)],
                None,
                &"0".repeat(64),
            ),
        )
        .expect("v");
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("wasm");
        let rep2 = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!rep2.comply_passed);
        assert_eq!(rep2.grade, Grade::F);
        assert_eq!(rep2.score, 0);
    }

    #[test]
    fn mutant_2_and_3_shacl_violation_and_empty_or_allow_empty_fail_g2() {
        let tmp = tempfile::tempdir().expect("tmp");
        let lcov_path = tmp.path().join("lcov.info");
        std::fs::write(&lcov_path, "SF:src/lib.rs\nDA:1,1\nend_of_record\n").expect("lcov");

        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("wasm");
        let v_toml = make_manifest(
            "demo",
            "wasm",
            &[("sim.wasm", VALID_WASM)],
            None,
            &"0".repeat(64),
        );

        write_dir_bundle(tmp.path(), &v_toml, VALID_CONTRACT_YAML, VALID_SHAPES_YAML);
        let pass = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: true,
                lcov_path: Some(lcov_path.clone()),
                ..VerifyOptions::default()
            },
        );
        assert!(pass.comply_passed, "{pass:?}");
        assert_eq!(pass.grade, Grade::APlus);
        assert_eq!(pass.score, 100);
        let att_json = pass
            .attestation
            .as_ref()
            .expect("attestation")
            .to_json_pretty();
        assert!(verify_attestation_digest(&att_json).expect("digest valid"));
        assert!(!pass.format_table().is_empty());
        assert!(pass.format_sarif().contains("2.1.0"));

        // Mutant 2: 1 SHACL violation forces G2 fail, grade F, score 0
        let bad_shacl =
            format!("{VALID_SHAPES_YAML}      - {{ path: ont:missingProp, minCount: 1 }}\n");
        std::fs::write(tmp.path().join("shapes.yaml"), bad_shacl).expect("bad shapes");
        let m2 = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: true,
                lcov_path: Some(lcov_path.clone()),
                ..VerifyOptions::default()
            },
        );
        assert!(!m2.comply_passed);
        assert!(!m2.gates[1].passed);
        assert_eq!(m2.grade, Grade::F);
        assert_eq!(m2.score, 0);

        // Mutant 3a: allowEmpty forbidden + Mutant 3b: missing Asset class + resolves + bad yaml + empty shapes
        for bad_shapes_body in [
            format!("{VALID_SHAPES_YAML}  - id: ae\n    targetClass: ont:Bundle\n    allowEmpty: \"excuse\"\n    properties: []\n"),
            VALID_SHAPES_YAML.replace("ont:Asset", "ont:OtherNode"),
            format!("{VALID_SHAPES_YAML}      - {{ path: ont:sha256, resolves: \"x\" }}\n"),
            "shapes: [".to_string(),
            "shapes:\n  - id: only\n    targetClass: ont:Bundle\n".to_string(),
            "entity: {type: pv-contract}\n".to_string(),
        ] {
            std::fs::write(tmp.path().join("shapes.yaml"), bad_shapes_body).expect("shapes");
            let r = verify_bundle(tmp.path(), &VerifyOptions::default());
            assert!(!r.comply_passed);
            assert!(!r.gates[1].passed);
        }
    }

    #[test]
    fn mutant_4_archive_tar_gz_and_flat_apr_modes_pass_and_detect_tampering() {
        let tmp_tar = tempfile::tempdir().expect("tmp tar");
        let html = b"<!doctype html><html lang=\"en\"><head><title>Sim</title></head><body>ok</body></html>";
        let gz = build_tar_gz(&[
            ("dist/sim_web_bg.wasm", VALID_WASM),
            (
                "dist/sim_web.js",
                b"// TODO: upstream glue only\nexport function glue() {}",
            ),
            ("dist/index.html", html),
        ]);
        std::fs::write(tmp_tar.path().join("bundle.tar.gz"), &gz).expect("write tar.gz");
        let verify_tar = make_manifest(
            "sim-tar",
            "simulation",
            &[
                ("dist/sim_web_bg.wasm", VALID_WASM),
                (
                    "dist/sim_web.js",
                    b"// TODO: upstream glue only\nexport function glue() {}",
                ),
                ("dist/index.html", html),
            ],
            Some("bundle.tar.gz"),
            &"0".repeat(64),
        );
        write_dir_bundle(
            tmp_tar.path(),
            &verify_tar,
            VALID_CONTRACT_YAML,
            VALID_SHAPES_YAML,
        );
        let pass_tar = verify_bundle(tmp_tar.path(), &VerifyOptions::default());
        assert!(pass_tar.comply_passed, "{pass_tar:?}");
        assert_eq!(pass_tar.grade, Grade::B);
        assert_eq!(pass_tar.score, 80);

        let bad_gz = build_tar_gz(&[
            ("dist/sim_web_bg.wasm", b"\0asm\x01\0\0\0\x00\x00"),
            ("dist/index.html", html),
        ]);
        std::fs::write(tmp_tar.path().join("bundle.tar.gz"), bad_gz).expect("bad tar.gz");
        let fail_tar = verify_bundle(tmp_tar.path(), &VerifyOptions::default());
        assert!(!fail_tar.comply_passed);
        assert_eq!(fail_tar.grade, Grade::F);

        let tmp_flat = tempfile::tempdir().expect("tmp flat");
        let payload = b"tensor-bytes";
        let mut apr1 = Vec::new();
        apr1.extend_from_slice(b"APR1");
        apr1.push(1);
        apr1.extend_from_slice(&[0, 0, 0]);
        apr1.extend_from_slice(&u32::try_from(payload.len()).expect("len").to_le_bytes());
        apr1.extend_from_slice(&sha2::Sha256::digest(payload));
        apr1.extend_from_slice(payload);

        std::fs::write(tmp_flat.path().join("iris.apr"), &apr1).expect("apr");
        std::fs::write(
            tmp_flat.path().join("iris.verify.toml"),
            make_manifest(
                "iris",
                "model",
                &[("iris.apr", &apr1)],
                None,
                &"0".repeat(64),
            ),
        )
        .expect("v");
        std::fs::write(
            tmp_flat.path().join("iris.contract.yaml"),
            VALID_CONTRACT_YAML
                .replace("kind: wasm", "kind: model-family")
                .replace("type: wasm", "type: model"),
        )
        .expect("c");
        std::fs::write(tmp_flat.path().join("iris.shapes.yaml"), VALID_SHAPES_YAML).expect("s");

        let pass_flat = verify_bundle(
            &tmp_flat.path().join("iris.verify.toml"),
            &VerifyOptions::default(),
        );
        assert!(pass_flat.comply_passed, "{pass_flat:?}");

        let mut bad_apr = apr1;
        let last = bad_apr.len() - 1;
        bad_apr[last] ^= 1;
        std::fs::write(tmp_flat.path().join("iris.apr"), bad_apr).expect("tamper apr");
        let fail_flat = verify_bundle(
            &tmp_flat.path().join("iris.verify.toml"),
            &VerifyOptions::default(),
        );
        assert!(!fail_flat.comply_passed);
        assert_eq!(fail_flat.score, 0);
    }

    #[test]
    fn mutant_5_traversal_inline_script_undeclared_js_and_proven_vs_provenance() {
        let tmp = tempfile::tempdir().expect("tmp");
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("wasm");

        let inline_html =
            b"<!doctype html><html lang=\"en\"><head><title>T</title></head><script>/* wasm */</script></html>";
        std::fs::write(tmp.path().join("index.html"), inline_html).expect("html");
        let v_inline = make_manifest(
            "demo",
            "wasm",
            &[("sim.wasm", VALID_WASM), ("index.html", inline_html)],
            None,
            &"0".repeat(64),
        );
        write_dir_bundle(
            tmp.path(),
            &v_inline,
            VALID_CONTRACT_YAML,
            VALID_SHAPES_YAML,
        );
        let fail_script = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!fail_script.comply_passed);
        assert!(!fail_script.gates[2].passed);

        let clean_html =
            b"<!doctype html><html lang=\"en\"><head><title>T</title></head><body>ok</body></html>";
        std::fs::write(tmp.path().join("index.html"), clean_html).expect("html");
        std::fs::write(tmp.path().join("extra.js"), b"console.log(1)").expect("extra js");
        let v_clean = make_manifest(
            "demo",
            "wasm",
            &[("sim.wasm", VALID_WASM), ("index.html", clean_html)],
            None,
            &"0".repeat(64),
        );
        write_dir_bundle(tmp.path(), &v_clean, VALID_CONTRACT_YAML, VALID_SHAPES_YAML);
        let fail_js = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!fail_js.comply_passed);
        assert!(!fail_js.gates[2].passed);
        std::fs::remove_file(tmp.path().join("extra.js")).expect("rm js");

        let v_esc = v_clean.replace("sim.wasm", "../sim.wasm");
        std::fs::write(tmp.path().join("VERIFY.toml"), v_esc).expect("esc");
        assert!(!verify_bundle(tmp.path(), &VerifyOptions::default()).gates[3].passed);

        // Human-facing "proven" in HTML / title fails G4, while "provenance" passes cleanly
        let proven_html =
            b"<!doctype html><html lang=\"en\"><head><title>Proven</title></head><body>ok</body></html>";
        std::fs::write(tmp.path().join("index.html"), proven_html).expect("proven html");
        let v_ph = make_manifest(
            "demo",
            "wasm",
            &[("sim.wasm", VALID_WASM), ("index.html", proven_html)],
            None,
            &"0".repeat(64),
        );
        std::fs::write(tmp.path().join("VERIFY.toml"), v_ph).expect("vph");
        assert!(!verify_bundle(tmp.path(), &VerifyOptions::default()).gates[3].passed);

        std::fs::write(tmp.path().join("index.html"), clean_html).expect("clean html");
        let v_proven = v_clean.replace("Demo Sim", "Proven Sim");
        std::fs::write(tmp.path().join("VERIFY.toml"), v_proven).expect("proven");
        assert!(!verify_bundle(tmp.path(), &VerifyOptions::default()).gates[3].passed);

        let v_provenance = v_clean.replace("Demo Sim", "Provenance Sim");
        std::fs::write(tmp.path().join("VERIFY.toml"), v_provenance).expect("provenance");
        let pass_provenance = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(pass_provenance.comply_passed, "{pass_provenance:?}");
    }

    #[test]
    fn mutant_6_notebook_monotonic_cells_and_replay_hash() {
        let tmp = tempfile::tempdir().expect("tmp");
        let nb_ok = br#"{
            "nbformat": 4,
            "cells": [
                {"cell_type": "code", "execution_count": 1, "outputs": [{"v": 1}]},
                {"cell_type": "code", "execution_count": 2, "outputs": [{"v": 2}]}
            ]
        }"#;
        let replay = canonical_notebook_output_sha256(nb_ok).expect("hash");

        let nb_contract = VALID_CONTRACT_YAML
            .replace("kind: wasm", "kind: notebook")
            .replace("type: wasm", "type: notebook");
        let nb_shapes = format!(
            "{VALID_SHAPES_YAML}  - id: cell-shape\n    targetClass: ont:NotebookCell\n    properties:\n      - {{ path: ont:executionCount, minCount: 1 }}\n"
        );
        std::fs::write(tmp.path().join("demo.ipynb"), nb_ok).expect("nb");
        write_dir_bundle(
            tmp.path(),
            &make_manifest("nb", "notebook", &[("demo.ipynb", nb_ok)], None, &replay),
            &nb_contract,
            &nb_shapes,
        );
        let pass_nb = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(pass_nb.comply_passed, "{pass_nb:?}");

        // Hash mismatch against valid notebook triggers G3 fail
        std::fs::write(
            tmp.path().join("VERIFY.toml"),
            make_manifest(
                "nb",
                "notebook",
                &[("demo.ipynb", nb_ok)],
                None,
                &"f".repeat(64),
            ),
        )
        .expect("bad replay");
        assert!(!verify_bundle(tmp.path(), &VerifyOptions::default()).gates[2].passed);

        // Out-of-order [1, 3, 2] fails G3 loudly
        let nb_bad = br#"{
            "nbformat": 4,
            "cells": [
                {"cell_type": "code", "execution_count": 1, "outputs": []},
                {"cell_type": "code", "execution_count": 3, "outputs": []},
                {"cell_type": "code", "execution_count": 2, "outputs": []}
            ]
        }"#;
        std::fs::write(tmp.path().join("demo.ipynb"), nb_bad).expect("nb bad write");
        std::fs::write(
            tmp.path().join("VERIFY.toml"),
            make_manifest("nb", "notebook", &[("demo.ipynb", nb_bad)], None, &replay),
        )
        .expect("v");
        let fail_nb = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!fail_nb.comply_passed);
        assert!(!fail_nb.gates[2].passed);
    }

    #[test]
    fn mutant_7_and_8_strict_lcov_forged_attestation_and_svg_badge_safety() {
        let tmp = tempfile::tempdir().expect("tmp");
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("wasm");
        std::fs::write(
            tmp.path().join("attestation.json"),
            r#"{"coverage":100,"score":100,"grade":"A+"}"#,
        )
        .expect("forged");
        write_dir_bundle(
            tmp.path(),
            &make_manifest(
                "<script>alert(1)</script>",
                "wasm",
                &[("sim.wasm", VALID_WASM)],
                None,
                &"0".repeat(64),
            ),
            VALID_CONTRACT_YAML,
            VALID_SHAPES_YAML,
        );

        let fail_strict = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: true,
                lcov_path: None,
                ..VerifyOptions::default()
            },
        );
        assert!(!fail_strict.comply_passed);
        assert!(!fail_strict.gates[4].passed);
        assert_eq!(fail_strict.grade, Grade::F);

        // Partial LCOV: non-strict caps below A+, strict fails closed
        let partial_lcov = tmp.path().join("partial.lcov");
        std::fs::write(&partial_lcov, "SF:a.rs\nDA:1,1\nDA:2,0\nend_of_record\n").expect("lcov");
        let non_strict_partial = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: false,
                lcov_path: Some(partial_lcov.clone()),
                ..VerifyOptions::default()
            },
        );
        assert!(non_strict_partial.comply_passed);
        assert!(!non_strict_partial.coverage_verified);
        assert!(non_strict_partial.score < 95);

        let strict_partial = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: true,
                lcov_path: Some(partial_lcov),
                ..VerifyOptions::default()
            },
        );
        assert!(!strict_partial.comply_passed);
        assert!(!strict_partial.gates[4].passed);

        // Unreadable LCOV fails G5
        assert!(
            !verify_bundle(
                tmp.path(),
                &VerifyOptions {
                    strict: false,
                    lcov_path: Some(tmp.path().join("nope.lcov")),
                    ..VerifyOptions::default()
                },
            )
            .gates[4]
                .passed
        );

        let non_strict = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(non_strict.comply_passed, "{non_strict:?}");
        assert!(!non_strict.coverage_verified);
        assert_eq!(non_strict.rubric.coverage, 0);
        assert_ne!(non_strict.grade, Grade::APlus);

        for theme in [BadgeTheme::Obsidian, BadgeTheme::Midnight] {
            let svg = render_badge(&BadgeInput {
                slug: &non_strict.slug,
                grade: non_strict.grade,
                score: non_strict.score,
                proof_tier: &non_strict.proof_tier,
                passed: non_strict.comply_passed,
                theme,
            });
            assert!(!svg.contains("<script"));
            check_svg_brand_safety(&svg, theme).expect("brand safe");
        }
    }

    #[test]
    fn covers_contract_sigma_satd_budget_and_manifest_scalar_error_branches() {
        let tmp = tempfile::tempdir().expect("tmp");
        assert!(load_bundle_sigma(Some(&tmp.path().join("missing.yaml"))).is_err());

        // Custom bad ontology.yaml + valid contract + missing shapes.yaml
        std::fs::write(tmp.path().join("ontology.yaml"), "bad: [").expect("bad ont");
        std::fs::write(tmp.path().join("contract.yaml"), VALID_CONTRACT_YAML).expect("valid c");
        let _ = std::fs::remove_file(tmp.path().join("shapes.yaml"));
        std::fs::write(
            tmp.path().join("VERIFY.toml"),
            make_manifest(
                "demo",
                "wasm",
                &[("sim.wasm", VALID_WASM)],
                None,
                &"0".repeat(64),
            ),
        )
        .expect("v");
        let bad_ont_missing_shapes = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!bad_ont_missing_shapes.gates[0].passed);
        assert!(!bad_ont_missing_shapes.gates[1].passed);

        // Empty shapes: [] triggers validate_shapes_strict Err
        std::fs::write(tmp.path().join("ontology.yaml"), CANONICAL_SHARE_SIGMA_YAML).expect("ont");
        std::fs::write(tmp.path().join("shapes.yaml"), "shapes: []\n").expect("empty shapes");
        let empty_shapes = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!empty_shapes.gates[1].passed);

        // Also cover http:// canonical_url, blank title, bad sha hex
        let http_manifest = make_manifest(
            "demo",
            "wasm",
            &[("sim.wasm", VALID_WASM)],
            None,
            &"0".repeat(64),
        )
        .replace("https://example.org/demo", "http://example.org/demo")
        .replace("Demo Sim", "   ")
        .replace(&sha256_hex(VALID_WASM), "NOTHEX");
        std::fs::write(tmp.path().join("VERIFY.toml"), http_manifest).expect("http m");
        let bad_scalars = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!bad_scalars.gates[3].passed);

        // Custom valid on-disk ontology + SHACL warning + relative og_image without https + missing wasm/notebook/model checks
        std::fs::write(tmp.path().join("ontology.yaml"), CANONICAL_SHARE_SIGMA_YAML).expect("ont");
        let html = b"<!doctype html><html><body>no lang or title</body></html>";
        std::fs::write(tmp.path().join("index.html"), html).expect("html");
        std::fs::write(tmp.path().join("og.png"), b"png").expect("og");
        std::fs::write(tmp.path().join("sim.wasm"), b"not-wasm").expect("bad wasm");
        std::fs::write(tmp.path().join("bad.apr"), b"GGUF").expect("bad apr");

        let v_bad = format!(
            "slug = \" \"\nkind = \"model\"\nversion = \" \"\nrev = \"badrev\"\narchive_sha256 = \"badhex\"\nmax_gzip_bytes = 0\nreplay_seed = 1\nreplay_hash = \"badhash\"\nzero_js = true\nno_panic = true\ntitle = \"Proven\"\nsummary = \"TODO fix\"\ncanonical_url = \"ftp://x\"\nog_image = \"missing.png\"\n\n[assets]\n\"sim.wasm\" = \"{}\"\n\"bad.apr\" = \"{}\"\n\"index.html\" = \"{}\"\n",
            sha256_hex(b"not-wasm"),
            sha256_hex(b"GGUF"),
            sha256_hex(html)
        );
        let c_bad = "metadata:\n  version: \"1.0.0\"\n  kind: simulation\n  description: \"Proven design\"\n  references: [\"r\"]\nentity:\n  type: ghost\nequations: {}\nproof_obligations:\n  - type: bound\n    property: \"Proven bound\"\nfalsification_tests:\n  - id: F1\n    rule: \"Proven rule\"\n    prediction: \"ok\"\n    test: t\n    if_fails: f\n";
        let s_warn = format!(
            "{VALID_SHAPES_YAML}      - {{ path: ont:optionalMissing, minCount: 1, severity: warning }}\n"
        );
        write_dir_bundle(tmp.path(), &v_bad, c_bad, &s_warn);
        let rep = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!rep.comply_passed);
        assert!(!rep.gates[0].passed);
        assert!(!rep.gates[2].passed);
        assert!(!rep.gates[3].passed);
        assert!(!rep.gates[4].passed);

        // Cover empty assets + over-budget gzip + SATD in HTML + kind checks
        std::fs::remove_file(tmp.path().join("ontology.yaml")).expect("rm ont");
        let empty_assets_v = format!(
            "slug = \"ok\"\nkind = \"wasm\"\nversion = \"1\"\nrev = \"{}\"\nmax_gzip_bytes = 1\nreplay_seed = 1\nreplay_hash = \"{}\"\nzero_js = true\nno_panic = true\ntitle = \"T\"\nsummary = \"S\"\ncanonical_url = \"https://x.org\"\nog_image = \"og.png\"\n\n[assets]\n\"index.html\" = \"{}\"\n",
            "0".repeat(40),
            "0".repeat(64),
            sha256_hex(b"TODO")
        );
        std::fs::write(tmp.path().join("index.html"), b"TODO").expect("html satd");
        std::fs::write(tmp.path().join("VERIFY.toml"), empty_assets_v).expect("v");
        std::fs::write(
            tmp.path().join("contract.yaml"),
            "metadata:\n  version: \"1.0.0\"\n  kind: wasm\n  description: ok\n  references: [\"r\"]\nequations:\n  f:\n    formula: \"y=x\"\n",
        )
        .expect("c");
        let r2 = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!r2.gates[0].passed);
        assert!(!r2.gates[2].passed);
        assert!(!r2.gates[3].passed);
        assert!(!r2.gates[4].passed);
    }

    #[test]
    fn covers_shareability_warnings_and_empty_kind_assets() {
        let tmp = tempfile::tempdir().expect("tmp");
        std::fs::write(tmp.path().join("og.png"), b"png").expect("og");
        // Cover empty assets map & notebook missing .ipynb & model missing .apr
        let m_no_assets = make_manifest("x", "notebook", &[], None, &"0".repeat(64));
        write_dir_bundle(tmp.path(), &m_no_assets, "bad: [", VALID_SHAPES_YAML);
        let r3 = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!r3.gates[0].passed);
        assert!(!r3.gates[2].passed);
        assert!(!r3.gates[3].passed);

        // Test model kind with 0 .apr files
        std::fs::write(tmp.path().join("ok.wasm"), VALID_WASM).expect("w");
        let m_model_missing = make_manifest(
            "x",
            "model",
            &[("ok.wasm", VALID_WASM)],
            None,
            &"0".repeat(64),
        );
        std::fs::write(tmp.path().join("VERIFY.toml"), m_model_missing).expect("vm");
        assert!(!verify_bundle(tmp.path(), &VerifyOptions::default()).gates[3].passed);

        // Passing bundle with http:// canonical_url and minimal html without lang/title covers score_shareability branches
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("sw");
        std::fs::write(
            tmp.path().join("index.html"),
            b"<html><body>no lang</body></html>",
        )
        .expect("h2");
        let v_http = make_manifest(
            "http-demo",
            "wasm",
            &[
                ("sim.wasm", VALID_WASM),
                ("index.html", b"<html><body>no lang</body></html>"),
            ],
            None,
            &"0".repeat(64),
        )
        .replace(
            "https://example.org/http-demo",
            "http://example.org/http-demo",
        );
        write_dir_bundle(tmp.path(), &v_http, VALID_CONTRACT_YAML, VALID_SHAPES_YAML);
        let r_http = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(r_http.comply_passed, "{r_http:?}");
        assert_eq!(r_http.rubric.shareability, 7);

        // Test SHACL warning deduction with passing bundle + relative og_image
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("sw");
        std::fs::write(
            tmp.path().join("index.html"),
            b"<html lang=\"en\"><title>T</title></html>",
        )
        .expect("h");
        let v_warn = format!(
            "slug = \"warn-demo\"\nkind = \"wasm\"\nversion = \"1.0.0\"\nrev = \"{}\"\nmax_gzip_bytes = 65536\nreplay_seed = 1\nreplay_hash = \"{}\"\nzero_js = true\nno_panic = true\ntitle = \"Demo\"\nsummary = \"Summary\"\ncanonical_url = \"https://example.org\"\nog_image = \"og.png\"\n\n[assets]\n\"sim.wasm\" = \"{}\"\n\"index.html\" = \"{}\"\n",
            "0".repeat(40),
            "0".repeat(64),
            sha256_hex(VALID_WASM),
            sha256_hex(b"<html lang=\"en\"><title>T</title></html>"),
        );
        let c_warn = VALID_CONTRACT_YAML;
        let s_warn_only = "shapes:\n  - id: bundle-shape\n    targetClass: ont:Bundle\n    properties:\n      - { path: ont:slug, minCount: 1 }\n      - { path: ont:optionalWarn, minCount: 1, severity: warning }\n  - id: contract-shape\n    targetClass: ont:Contract\n    properties:\n      - { path: ont:id, minCount: 1 }\n  - id: asset-shape\n    targetClass: ont:Asset\n    properties:\n      - { path: ont:sha256, minCount: 1 }\n";
        write_dir_bundle(tmp.path(), &v_warn, c_warn, s_warn_only);
        let r_warn = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(r_warn.comply_passed, "{r_warn:?}");
        assert_eq!(r_warn.rubric.pv_shacl, 29);
    }

    #[test]
    fn covers_sigma_errors_schema_errors_empty_shapes_and_bindings() {
        let tmp = tempfile::tempdir().expect("tmp");
        let bad_ont = tmp.path().join("bad-ont.yaml");
        std::fs::write(
            &bad_ont,
            "schema: ont-sigma-v1\nconcepts: {}\nsubsumes:\n  - {sub: Missing, sup: AlsoMissing}\n",
        )
        .expect("ont");
        assert!(load_bundle_sigma(Some(&bad_ont)).is_err());

        let m_bad_arch_sha = format!(
            "slug = \"bad-arch\"\nkind = \"wasm\"\nversion = \"1.0.0\"\nrev = \"{}\"\narchive_sha256 = \"not-hex\"\nmax_gzip_bytes = 65536\nreplay_seed = 1\nreplay_hash = \"{}\"\nzero_js = true\nno_panic = true\ntitle = \"Demo\"\nsummary = \"Summary\"\ncanonical_url = \"https://example.org\"\nog_image = \"og.png\"\n\n[assets]\n\"sim.wasm\" = \"{}\"\n\"index.html\" = \"{}\"\n",
            "0".repeat(40),
            "0".repeat(64),
            sha256_hex(VALID_WASM),
            sha256_hex(b"<html lang=\"en\"><title>T</title></html>"),
        );
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("sw");
        std::fs::write(
            tmp.path().join("index.html"),
            b"<html lang=\"en\"><title>T</title></html>",
        )
        .expect("h");
        let c_schema_and_sigma_err = r#"metadata:
  version: "1.0.0"
  kind: wasm
  description: "broken"
  references: []
entity:
  type: undeclared_custom_kind
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "p"
    formal: "∀x: f(x) = x"
falsification_tests:
  - id: F1
    rule: "r"
    prediction: "p"
    if_fails: "bad"
"#;
        write_dir_bundle(
            tmp.path(),
            &m_bad_arch_sha,
            c_schema_and_sigma_err,
            "shapes: []\n",
        );
        let bind_file = tmp.path().join("binding.yaml");
        std::fs::write(
            &bind_file,
            "version: \"1.0.0\"\ntarget_crate: demo\nbindings:\n  - contract: bad-arch.yaml\n    equation: f\n    status: implemented\n",
        )
        .expect("bind");
        let lean_dir = tmp.path().join("lean");
        std::fs::create_dir_all(&lean_dir).expect("lean");
        let r_edges = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: false,
                lcov_path: None,
                binding_path: Some(bind_file),
                lean_root: Some(lean_dir),
            },
        );
        assert!(!r_edges.comply_passed);
        assert!(!r_edges.gates[0].passed);
        assert!(!r_edges.gates[1].passed);
        assert!(!r_edges.gates[3].passed);

        let parsed_manifest: VerifyManifest = toml::from_str(&m_bad_arch_sha).expect("m");
        let (empty_g2, empty_rep) = evaluate_shacl_report(
            &parsed_manifest,
            &provable_contracts::ontology::rdf::Graph::new(),
            &[],
        );
        assert!(!empty_g2.passed);
        assert!(empty_rep.is_none());
    }

    #[test]
    fn covers_sigma_outcomes_unnameable_iris_bad_binding_and_brand_slug() {
        let tmp = tempfile::tempdir().expect("tmp");
        let parsed_manifest: VerifyManifest = toml::from_str(&make_manifest(
            "red-black-tree",
            "wasm",
            &[("sim.wasm", VALID_WASM)],
            None,
            &"0".repeat(64),
        ))
        .expect("m");
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("w");
        write_dir_bundle(
            tmp.path(),
            &make_manifest(
                "red-black-tree",
                "wasm",
                &[("sim.wasm", VALID_WASM)],
                None,
                &"0".repeat(64),
            ),
            VALID_CONTRACT_YAML,
            VALID_SHAPES_YAML,
        );
        let r_brand_slug = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!r_brand_slug.comply_passed);
        assert!(!r_brand_slug.gates[3].passed);

        // Cover evaluate_sigma_outcome NoSigma + Malformed, unnameable RDF IRI, and invalid binding_path
        let mut sig_findings = Vec::new();
        evaluate_sigma_outcome(SigmaOutcome::NoSigma, &mut sig_findings);
        evaluate_sigma_outcome(
            SigmaOutcome::Malformed(
                provable_contracts::ontology::sigma::SigmaError::SubsumesUndeclared {
                    concept: "X".to_string(),
                },
            ),
            &mut sig_findings,
        );
        assert_eq!(sig_findings.len(), 2);

        let mut bad_iri_graph = provable_contracts::ontology::rdf::Graph::new();
        bad_iri_graph.insert(
            "b:1",
            "ont:customPred",
            provable_contracts::ontology::rdf::Term::iri("ont:CustomClass"),
        );
        let shapes_ok = parse_shapes_str("bad-arch", VALID_SHAPES_YAML).expect("shapes");
        let (unn_g2, _) = evaluate_shacl_report(&parsed_manifest, &bad_iri_graph, &shapes_ok);
        assert!(!unn_g2.passed);

        let empty_lcov = tmp.path().join("vacuous.info");
        std::fs::write(&empty_lcov, "SF:a.rs\nLF:0\nend_of_record\n").expect("lcov");
        let r_bad_bind = verify_bundle(
            tmp.path(),
            &VerifyOptions {
                strict: false,
                lcov_path: Some(empty_lcov),
                binding_path: Some(tmp.path().join("missing-binding.yaml")),
                lean_root: None,
            },
        );
        assert!(!r_bad_bind.gates[0].passed);
        assert!(!r_bad_bind.gates[4].passed);
    }

    #[test]
    fn must_refuse_vacuous_shacl_shapes_and_symlinked_core_metadata_in_archive_and_flat() {
        // Finding 1.6a: vacuous SHACL shapes (properties: []) must fail G2
        let tmp = tempfile::tempdir().expect("tmp");
        std::fs::write(tmp.path().join("sim.wasm"), VALID_WASM).expect("wasm");
        let v_toml = make_manifest(
            "vac-demo",
            "wasm",
            &[("sim.wasm", VALID_WASM)],
            None,
            &"0".repeat(64),
        );
        let vacuous_shapes = r#"shapes:
  - id: bundle-shape
    targetClass: ont:Bundle
    properties: []
  - id: contract-shape
    targetClass: ont:Contract
    properties: []
  - id: asset-shape
    targetClass: ont:Asset
    properties: []
"#;
        write_dir_bundle(tmp.path(), &v_toml, VALID_CONTRACT_YAML, vacuous_shapes);
        let r_vac = verify_bundle(tmp.path(), &VerifyOptions::default());
        assert!(!r_vac.comply_passed, "vacuous SHACL shapes must not pass");
        assert!(!r_vac.gates[1].passed, "G2 must fail on vacuous shapes");
        assert_eq!(r_vac.grade, Grade::F);
        assert_eq!(r_vac.score, 0);

        // Finding 1.4: symlinked VERIFY.toml, contract.yaml, shapes.yaml, ontology.yaml
        // must fail in BOTH archive layout and flat layout
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().expect("outside");
            let gz = build_tar_gz(&[("sim.wasm", VALID_WASM)]);
            let v_arch = make_manifest(
                "arch-sym",
                "wasm",
                &[("sim.wasm", VALID_WASM)],
                Some("bundle.tar.gz"),
                &"0".repeat(64),
            );
            std::fs::write(outside.path().join("VERIFY.toml"), &v_arch).expect("v");
            std::fs::write(outside.path().join("contract.yaml"), VALID_CONTRACT_YAML).expect("c");
            std::fs::write(outside.path().join("shapes.yaml"), VALID_SHAPES_YAML).expect("s");
            std::fs::write(
                outside.path().join("ontology.yaml"),
                CANONICAL_SHARE_SIGMA_YAML,
            )
            .expect("o");

            for sym_file in [
                "VERIFY.toml",
                "contract.yaml",
                "shapes.yaml",
                "ontology.yaml",
            ] {
                let bdir = tempfile::tempdir().expect("bdir");
                std::fs::write(bdir.path().join("bundle.tar.gz"), &gz).expect("gz");
                write_dir_bundle(bdir.path(), &v_arch, VALID_CONTRACT_YAML, VALID_SHAPES_YAML);
                let target_file = bdir.path().join(sym_file);
                let _ = std::fs::remove_file(&target_file);
                std::os::unix::fs::symlink(outside.path().join(sym_file), &target_file)
                    .expect("symlink");
                let r = verify_bundle(bdir.path(), &VerifyOptions::default());
                assert!(
                    !r.comply_passed,
                    "archive layout must refuse symlinked {sym_file}: {r:?}"
                );
            }

            let v_flat = make_manifest(
                "flat-sym",
                "wasm",
                &[("sim.wasm", VALID_WASM)],
                None,
                &"0".repeat(64),
            );
            std::fs::write(outside.path().join("flat-sym.verify.toml"), &v_flat).expect("vf");
            std::fs::write(
                outside.path().join("flat-sym.contract.yaml"),
                VALID_CONTRACT_YAML,
            )
            .expect("cf");
            std::fs::write(
                outside.path().join("flat-sym.shapes.yaml"),
                VALID_SHAPES_YAML,
            )
            .expect("sf");

            for sym_file in [
                "flat-sym.verify.toml",
                "flat-sym.contract.yaml",
                "flat-sym.shapes.yaml",
                "ontology.yaml",
            ] {
                let fdir = tempfile::tempdir().expect("fdir");
                std::fs::write(fdir.path().join("sim.wasm"), VALID_WASM).expect("wasm");
                std::fs::write(fdir.path().join("flat-sym.verify.toml"), &v_flat).expect("vf");
                std::fs::write(
                    fdir.path().join("flat-sym.contract.yaml"),
                    VALID_CONTRACT_YAML,
                )
                .expect("cf");
                std::fs::write(fdir.path().join("flat-sym.shapes.yaml"), VALID_SHAPES_YAML)
                    .expect("sf");
                let target_file = fdir.path().join(sym_file);
                let _ = std::fs::remove_file(&target_file);
                std::os::unix::fs::symlink(outside.path().join(sym_file), &target_file)
                    .expect("symlink");
                let r = verify_bundle(
                    &fdir.path().join("flat-sym.verify.toml"),
                    &VerifyOptions::default(),
                );
                assert!(
                    !r.comply_passed,
                    "flat layout must refuse symlinked {sym_file}: {r:?}"
                );
            }
        }
    }
}
