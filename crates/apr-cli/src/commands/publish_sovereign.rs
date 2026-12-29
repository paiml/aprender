//! Sovereign Hugging Face publishing CLI subcommands (`APR-PUBLISH-001`).

use crate::error::CliError;
use crate::PublishSovereignCommands;
use aprender::publish_sovereign::{
    check_no_python_loaders, eval_publish_gate, validate_manifest, verify_card_matches,
    PublishError, PublishManifest,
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

fn validate_contract_filter(contract: Option<&str>) -> Result<&str, CliError> {
    const ALLOWED: &[&str] = &[
        "PV-PUB-001",
        "PV-PUB-002",
        "PV-PUB-003",
        "PV-PUB-004",
        "PV-PUB-005",
        "PV-PUB-006",
        "PV-PUB-001..006",
    ];
    let label = contract.unwrap_or("PV-PUB-001..006");
    if !ALLOWED.contains(&label) {
        return Err(CliError::ValidationFailed(format!(
            "unknown --contract '{label}'; expected PV-PUB-001..006 or PV-PUB-001 through PV-PUB-006"
        )));
    }
    Ok(label)
}

/// Dispatch `apr publish {check, card, ...}` subcommands, rejecting mixed legacy flags.
pub(crate) fn dispatch_checked(
    action: &PublishSovereignCommands,
    legacy_flags: &[bool],
    json: bool,
) -> Result<(), CliError> {
    if legacy_flags.iter().any(|&set| set) {
        return Err(CliError::ValidationFailed(
            "legacy publish flags cannot be combined with sovereign subcommands".to_string(),
        ));
    }
    match action {
        PublishSovereignCommands::Check { dir, contract } => {
            run_check(dir, contract.as_deref(), json)
        }
    }
}

/// Execute `apr publish check --dir <DIR> [--contract PV-PUB-001]`.
pub(crate) fn run_check(dir: &Path, contract: Option<&str>, json: bool) -> Result<(), CliError> {
    let contract_label = validate_contract_filter(contract)?;
    let manifest = load_manifest(dir)?;
    let check = validate_manifest(&manifest).map_err(map_err)?;
    check_no_python_loaders(dir).map_err(map_err)?;
    let readme = dir.join("README.md");
    if readme.exists() {
        verify_card_matches(&manifest, &read_text(&readme)?).map_err(map_err)?;
    }
    let verdict = eval_publish_gate(&check);
    if json {
        let out = serde_json::json!({
            "schema": manifest.schema, "repo_id": manifest.repo_id,
            "contract": contract_label, "verdict": format!("{verdict:?}"), "check": check,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else {
        println!(
            "PASS: {} ({contract_label}) verdict={verdict:?}",
            manifest.repo_id
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "publish_sovereign_tests.rs"]
mod tests;
