//! Deterministic receipt-backed Hugging Face Model Card renderer (`PV-PUB-002`).

use super::manifest::{HubRepoKind, PublishManifest};
use super::receipt_gate::validate_manifest;
use super::PublishError;
use std::fmt::Write as _;

const DEFAULT_MODEL_PIPELINE_TAG: &str = "text-generation";

fn yaml_quote(value: &str) -> Result<String, PublishError> {
    serde_json::to_string(value)
        .map_err(|e| PublishError::HubTransport(format!("failed to encode YAML scalar: {e}")))
}

fn normalize_f64(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn md_cell(value: &str) -> String {
    value
        .replace('|', "\\|")
        .replace('`', "'")
        .replace(['\r', '\n'], " ")
}

fn write_model_index(
    out: &mut String,
    manifest: &PublishManifest,
    pipeline_tag: &str,
) -> Result<(), PublishError> {
    if manifest.repo_kind != HubRepoKind::Model || manifest.receipts.metrics.is_empty() {
        return Ok(());
    }
    out.push_str("model-index:\n");
    let _ = writeln!(out, "  - name: {}", yaml_quote(&manifest.repo_id)?);
    out.push_str("    results:\n");
    let quoted_task = yaml_quote(pipeline_tag)?;
    for m in &manifest.receipts.metrics {
        let label = format!("{} (Receipt-Backed)", m.metric_name);
        let val = normalize_f64(m.value);
        out.push_str("      - task:\n");
        let _ = writeln!(out, "          type: {quoted_task}");
        out.push_str("        dataset:\n");
        let _ = writeln!(out, "          name: {}", yaml_quote(&m.benchmark_name)?);
        let _ = writeln!(out, "          type: {}", yaml_quote(&m.dataset_repo_id)?);
        out.push_str("        metrics:\n");
        let _ = writeln!(out, "          - name: {}", yaml_quote(&label)?);
        let _ = writeln!(out, "            type: {}", yaml_quote(&m.metric_name)?);
        let _ = writeln!(out, "            value: {val:.6}");
    }
    Ok(())
}

fn write_frontmatter(out: &mut String, manifest: &PublishManifest) -> Result<(), PublishError> {
    let pipeline_tag = manifest
        .pipeline_tag
        .as_deref()
        .unwrap_or(DEFAULT_MODEL_PIPELINE_TAG);

    out.push_str("---\n");
    out.push_str("license: apache-2.0\n");
    out.push_str("library_name: aprender\n");
    if manifest.repo_kind == HubRepoKind::Model {
        let _ = writeln!(out, "pipeline_tag: {}", yaml_quote(pipeline_tag)?);
    }
    if let Some(base) = &manifest.base_model {
        let _ = writeln!(out, "base_model: {}", yaml_quote(base)?);
    }
    if !manifest.dataset_repos.is_empty() {
        out.push_str("datasets:\n");
        for ds in &manifest.dataset_repos {
            let _ = writeln!(out, "  - {}", yaml_quote(ds)?);
        }
    }
    out.push_str("tags:\n");
    for tag in [
        "rust",
        "aprender",
        "apr-format",
        "sovereign-ai",
        "provable-contracts",
        "zero-python",
    ] {
        let _ = writeln!(out, "  - {tag}");
    }
    write_model_index(out, manifest, pipeline_tag)?;
    out.push_str("---\n\n");
    Ok(())
}

fn write_tables(out: &mut String, manifest: &PublishManifest) {
    if !manifest.receipts.metrics.is_empty() {
        out.push_str("## Verified Evaluation Receipts\n\n");
        out.push_str("| Benchmark | Dataset | Metric | Value | Receipt BLAKE3 |\n");
        out.push_str("| :--- | :--- | :--- | ---: | :--- |\n");
        for m in &manifest.receipts.metrics {
            let val = normalize_f64(m.value);
            let _ = writeln!(
                out,
                "| {} | {} | {} | {val:.6} | `{}` |",
                md_cell(&m.benchmark_name),
                md_cell(&m.dataset_repo_id),
                md_cell(&m.metric_name),
                m.receipt_blake3
            );
        }
        out.push('\n');
    }
    if !manifest.artifacts.is_empty() {
        out.push_str("## Release Artifacts\n\n");
        out.push_str("| Path | Format | Bytes | Min VRAM (MiB) | SHA-256 |\n");
        out.push_str("| :--- | :--- | ---: | ---: | :--- |\n");
        for a in &manifest.artifacts {
            let vram = a
                .min_vram_mib
                .map_or_else(|| "-".to_string(), |v| v.to_string());
            let rel = md_cell(&a.rel_path.display().to_string());
            let _ = writeln!(
                out,
                "| `{rel}` | `{}` | {} | {} | `{}` |",
                a.format.as_label(),
                a.size_bytes,
                vram,
                a.sha256
            );
        }
    }
}

/// Deterministic Model Card renderer bound to verified local receipts.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelCardRenderer;

impl ModelCardRenderer {
    /// Render `README.md` YAML frontmatter and Markdown tables strictly from verified receipts.
    ///
    /// Calls [`validate_manifest`] first so unverified or unhashed manifests cannot render.
    pub fn render_verified_card(manifest: &PublishManifest) -> Result<String, PublishError> {
        validate_manifest(manifest)?;
        let mut out = String::new();
        write_frontmatter(&mut out, manifest)?;
        let _ = writeln!(out, "# {}\n", md_cell(&manifest.repo_id));
        out.push_str("## Sovereign Provenance\n\n");
        let _ = writeln!(out, "- **Schema:** `{}`", md_cell(&manifest.schema));
        let _ = writeln!(
            out,
            "- **Release Tag:** `{}`",
            md_cell(&manifest.crate_version_tag)
        );
        let _ = writeln!(out, "- **Git SHA:** `{}`", md_cell(&manifest.git_sha));
        let _ = writeln!(
            out,
            "- **Lean 4 Zero-Sorry:** `{}`",
            manifest.receipts.lean4_zero_sorry_verified
        );
        let _ = writeln!(
            out,
            "- **PV Contracts Passed:** `{}`\n",
            md_cell(&manifest.receipts.pv_contracts_passed.join(", "))
        );
        write_tables(&mut out, manifest);
        Ok(out)
    }
}

/// Enforce byte-for-byte zero hand-edit drift between `existing_readme` and the receipt card (`PV-PUB-002`).
pub fn verify_card_matches(
    manifest: &PublishManifest,
    existing_readme: &str,
) -> Result<(), PublishError> {
    let expected = ModelCardRenderer::render_verified_card(manifest)?;
    if expected.as_bytes() == existing_readme.as_bytes() {
        Ok(())
    } else {
        Err(PublishError::CardDriftDetected)
    }
}

#[cfg(test)]
#[path = "card_tests.rs"]
mod tests;
