//! Deterministic receipt-backed Hugging Face Model Card renderer (`PV-PUB-002`).

use super::manifest::{HubRepoKind, PublishManifest};
use super::receipt_gate::validate_manifest;
use super::PublishError;
use std::fmt::Write as _;

/// Deterministic Model Card renderer bound to verified local receipts.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelCardRenderer;

impl ModelCardRenderer {
    /// Render `README.md` YAML frontmatter and Markdown tables strictly from verified receipts.
    ///
    /// Calls [`validate_manifest`] first so unverified or unhashed manifests cannot render.
    pub fn render_verified_card(manifest: &PublishManifest) -> Result<String, PublishError> {
        validate_manifest(manifest)?;

        let pipeline_tag = match manifest.repo_kind {
            HubRepoKind::Model => "text-generation",
            HubRepoKind::Dataset => "tabular-classification",
            HubRepoKind::StaticSpace => "other",
        };

        let mut out = String::new();
        out.push_str("---\n");
        out.push_str("license: apache-2.0\n");
        out.push_str("library_name: aprender\n");
        if manifest.repo_kind == HubRepoKind::Model {
            let _ = writeln!(out, "pipeline_tag: {pipeline_tag}");
        }
        if let Some(base) = &manifest.base_model {
            let _ = writeln!(out, "base_model: {base}");
        }
        if !manifest.dataset_repos.is_empty() {
            out.push_str("datasets:\n");
            for ds in &manifest.dataset_repos {
                let _ = writeln!(out, "  - {ds}");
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
        if !manifest.receipts.metrics.is_empty() {
            out.push_str("model-index:\n");
            let _ = writeln!(out, "  - name: {}", manifest.repo_id);
            out.push_str("    results:\n");
            for m in &manifest.receipts.metrics {
                out.push_str("      - task:\n");
                let _ = writeln!(out, "          type: {pipeline_tag}");
                out.push_str("        dataset:\n");
                let _ = writeln!(out, "          name: {}", m.benchmark_name);
                let _ = writeln!(out, "          type: {}", m.dataset_repo_id);
                out.push_str("        metrics:\n");
                let _ = writeln!(out, "          - name: {} (Receipt-Backed)", m.metric_name);
                let _ = writeln!(out, "            type: {}", m.metric_name);
                let _ = writeln!(out, "            value: {:.6}", m.value);
            }
        }
        out.push_str("---\n\n");

        let _ = writeln!(out, "# {}\n", manifest.repo_id);
        out.push_str("## Sovereign Provenance\n\n");
        let _ = writeln!(out, "- **Schema:** `{}`", manifest.schema);
        let _ = writeln!(out, "- **Release Tag:** `{}`", manifest.crate_version_tag);
        let _ = writeln!(out, "- **Git SHA:** `{}`", manifest.git_sha);
        let _ = writeln!(
            out,
            "- **Lean 4 Zero-Sorry:** `{}`",
            manifest.receipts.lean4_zero_sorry_verified
        );
        let _ = writeln!(
            out,
            "- **PV Contracts Passed:** `{}`\n",
            manifest.receipts.pv_contracts_passed.join(", ")
        );

        if !manifest.receipts.metrics.is_empty() {
            out.push_str("## Verified Evaluation Receipts\n\n");
            out.push_str("| Benchmark | Dataset | Metric | Value | Receipt BLAKE3 |\n");
            out.push_str("| :--- | :--- | :--- | ---: | :--- |\n");
            for m in &manifest.receipts.metrics {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {:.6} | `{}` |",
                    m.benchmark_name, m.dataset_repo_id, m.metric_name, m.value, m.receipt_blake3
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
                let _ = writeln!(
                    out,
                    "| `{}` | `{}` | {} | {} | `{}` |",
                    a.rel_path.display(),
                    a.format.as_label(),
                    a.size_bytes,
                    vram,
                    a.sha256
                );
            }
        }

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
