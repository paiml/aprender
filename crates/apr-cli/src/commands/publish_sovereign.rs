//! Sovereign Hugging Face publishing CLI subcommands (`APR-PUBLISH-001`).
//!
//! Implements `apr publish {check, card, push, dataset}` backed by
//! `aprender::publish_sovereign` (`PV-PUB-001`..`006`).

use crate::error::CliError;
use aprender::publish_sovereign::{
    check_no_python_loaders, enforce_network_policy, eval_publish_gate, validate_manifest,
    verify_card_matches, HubRepoKind, ModelCardRenderer, PublishError, PublishLedgerRecord,
    PublishManifest,
};
use std::fs;
use std::path::Path;

fn map_err(err: PublishError) -> CliError {
    CliError::ValidationFailed(err.to_string())
}

fn read_text(path: &Path) -> Result<String, CliError> {
    fs::read_to_string(path)
        .map_err(|e| CliError::ValidationFailed(format!("failed to read {}: {e}", path.display())))
}

fn load_manifest(dir: &Path) -> Result<PublishManifest, CliError> {
    if !dir.exists() {
        return Err(CliError::FileNotFound(dir.to_path_buf()));
    }
    let primary = dir.join("provenance.receipt.json");
    let path = [primary.clone(), dir.join("publish-manifest.json")]
        .into_iter()
        .find(|p| p.exists())
        .ok_or(CliError::FileNotFound(primary))?;
    PublishManifest::from_json_str(&read_text(&path)?).map_err(map_err)
}

fn verify_readme_if_present(dir: &Path, manifest: &PublishManifest) -> Result<(), CliError> {
    let readme = dir.join("README.md");
    if readme.exists() {
        verify_card_matches(manifest, &read_text(&readme)?).map_err(map_err)?;
    }
    Ok(())
}

fn verify_repo_and_tag(manifest: &PublishManifest, repo: &str, tag: &str) -> Result<(), CliError> {
    if !repo.contains('/') || repo.split('/').count() != 2 {
        return Err(CliError::ValidationFailed(format!(
            "Invalid repo ID '{repo}'. Expected format: org/repo-name"
        )));
    }
    if tag.trim().is_empty() {
        return Err(CliError::ValidationFailed(
            "Immutable release --tag cannot be empty".to_string(),
        ));
    }
    if manifest.repo_id != repo {
        return Err(CliError::ValidationFailed(format!(
            "PV-PUB-004 halt: manifest repo_id '{}' does not match --repo '{repo}'",
            manifest.repo_id
        )));
    }
    if manifest.crate_version_tag != tag {
        return Err(CliError::ValidationFailed(format!(
            "PV-PUB-004 halt: manifest tag '{}' does not match --tag '{tag}'",
            manifest.crate_version_tag
        )));
    }
    Ok(())
}

fn finalize_publish(
    dir: &Path,
    manifest: &PublishManifest,
    kind_label: &str,
    allow_network: bool,
    json: bool,
) -> Result<(), CliError> {
    if allow_network {
        let has_token = std::env::var("HF_TOKEN").is_ok_and(|t| !t.trim().is_empty());
        enforce_network_policy(true, has_token).map_err(map_err)?;
    }
    let ledger = PublishLedgerRecord::from_manifest(manifest, "dry-run", !allow_network);
    let ledger_path = dir.join("publish-ledger.json");
    let body = ledger.to_json_pretty().map_err(map_err)?;
    fs::write(&ledger_path, &body).map_err(|e| {
        CliError::ValidationFailed(format!("failed to write {}: {e}", ledger_path.display()))
    })?;
    if json {
        println!("{body}");
    } else {
        let mode = if allow_network {
            "network"
        } else {
            "offline-dry-run"
        };
        println!(
            "publish {kind_label} ({mode}): {}@{} -> {}",
            manifest.repo_id,
            manifest.crate_version_tag,
            ledger_path.display()
        );
    }
    Ok(())
}

/// Execute `apr publish check --dir <DIR> [--contract PV-PUB-001]`.
pub(crate) fn run_check(dir: &Path, contract: Option<&str>, json: bool) -> Result<(), CliError> {
    let manifest = load_manifest(dir)?;
    let check = validate_manifest(&manifest).map_err(map_err)?;
    if manifest.repo_kind == HubRepoKind::Dataset {
        check_no_python_loaders(dir).map_err(map_err)?;
    }
    verify_readme_if_present(dir, &manifest)?;
    let verdict = eval_publish_gate(&check);
    if json {
        let out = serde_json::json!({
            "schema": manifest.schema,
            "repo_id": manifest.repo_id,
            "contract": contract.unwrap_or("PV-PUB-001..006"),
            "verdict": format!("{verdict:?}"),
            "check": check,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else {
        println!(
            "PASS: {} ({}) verdict={verdict:?}",
            manifest.repo_id,
            contract.unwrap_or("PV-PUB-001..006")
        );
    }
    Ok(())
}

/// Execute `apr publish card --dir <DIR> --out <README.md>`.
pub(crate) fn run_card(dir: &Path, out: &Path, json: bool) -> Result<(), CliError> {
    let manifest = load_manifest(dir)?;
    let rendered = ModelCardRenderer::render_verified_card(&manifest).map_err(map_err)?;
    fs::write(out, &rendered).map_err(|e| {
        CliError::ValidationFailed(format!("failed to write {}: {e}", out.display()))
    })?;
    if json {
        let payload = serde_json::json!({
            "repo_id": manifest.repo_id,
            "out": out.display().to_string(),
            "bytes": rendered.len(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    } else {
        println!(
            "Wrote verified Model Card for {} to {} ({} bytes)",
            manifest.repo_id,
            out.display(),
            rendered.len()
        );
    }
    Ok(())
}

/// Execute `apr publish push --dir <DIR> --repo <ORG/REPO> --tag <TAG> [--allow-network]`.
pub(crate) fn run_push(
    dir: &Path,
    repo: &str,
    tag: &str,
    allow_network: bool,
    json: bool,
) -> Result<(), CliError> {
    let manifest = load_manifest(dir)?;
    verify_repo_and_tag(&manifest, repo, tag)?;
    validate_manifest(&manifest).map_err(map_err)?;
    verify_readme_if_present(dir, &manifest)?;
    finalize_publish(dir, &manifest, "push", allow_network, json)
}

/// Execute `apr publish dataset --dir <DIR> --repo <ORG/REPO> --tag <TAG> [--allow-network]`.
pub(crate) fn run_dataset(
    dir: &Path,
    repo: &str,
    tag: &str,
    allow_network: bool,
    json: bool,
) -> Result<(), CliError> {
    check_no_python_loaders(dir).map_err(map_err)?;
    let manifest = load_manifest(dir)?;
    if manifest.repo_kind != HubRepoKind::Dataset {
        return Err(CliError::ValidationFailed(
            "PV-PUB-005 halt: manifest repo_kind must be Dataset".to_string(),
        ));
    }
    verify_repo_and_tag(&manifest, repo, tag)?;
    validate_manifest(&manifest).map_err(map_err)?;
    finalize_publish(dir, &manifest, "dataset", allow_network, json)
}

#[cfg(test)]
#[path = "publish_sovereign_tests.rs"]
mod tests;
