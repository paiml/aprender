//! Sovereign Hugging Face publishing CLI subcommands (`APR-PUBLISH-001`).

use crate::error::CliError;
use crate::PublishSovereignCommands;
use aprender::publish_sovereign::{
    check_no_python_loaders, enforce_network_policy, eval_publish_gate, is_safe_rel_path,
    is_valid_hf_repo_id, is_valid_release_tag, validate_manifest, verify_card_matches,
    verify_lineage_pin, HubReleasePin, HubRepoKind, ModelCardRenderer, PublishError,
    PublishLedgerRecord, PublishManifest,
};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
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

fn hash_file_streaming(path: &Path) -> Result<(u64, String, String), CliError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        CliError::ValidationFailed(format!(
            "PV-PUB-004 halt: missing artifact {}: {e}",
            path.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(CliError::ValidationFailed(format!(
            "PV-PUB-004 halt: artifact must be a regular non-symlink file: {}",
            path.display()
        )));
    }
    let mut file = fs::File::open(path).map_err(|e| {
        CliError::ValidationFailed(format!("failed to open {}: {e}", path.display()))
    })?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = [0u8; 65_536];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            CliError::ValidationFailed(format!("failed to read {}: {e}", path.display()))
        })?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        b3.update(&buf[..n]);
        total += n as u64;
    }
    let mut sha_hex = String::with_capacity(64);
    for byte in sha.finalize() {
        let _ = write!(sha_hex, "{byte:02x}");
    }
    Ok((total, sha_hex, b3.finalize().to_hex().to_string()))
}

fn verify_bundle_artifacts(dir: &Path, manifest: &PublishManifest) -> Result<(), CliError> {
    for artifact in &manifest.artifacts {
        if !is_safe_rel_path(&artifact.rel_path) {
            return Err(map_err(PublishError::InvalidManifest(format!(
                "unsafe artifact path '{}'",
                artifact.rel_path.display()
            ))));
        }
        let full = dir.join(&artifact.rel_path);
        let (bytes, sha256, blake3) = hash_file_streaming(&full)?;
        if bytes != artifact.size_bytes {
            return Err(map_err(PublishError::LineageMismatch(format!(
                "size mismatch for {}: manifest={} disk={bytes}",
                artifact.rel_path.display(),
                artifact.size_bytes
            ))));
        }
        if blake3 != artifact.blake3 {
            return Err(map_err(PublishError::LineageMismatch(format!(
                "BLAKE3 mismatch for {}",
                artifact.rel_path.display()
            ))));
        }
        let pin = HubReleasePin {
            expected_model_hash: artifact.sha256.clone(),
            uploaded_apr_hash: sha256,
            receipt_model_hash: artifact.sha256.clone(),
            tag_immutable: true,
        };
        verify_lineage_pin(&pin).map_err(map_err)?;
    }
    Ok(())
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
        PublishSovereignCommands::Card { dir, out } => run_card(dir, out, json),
        PublishSovereignCommands::Push {
            dir,
            repo,
            tag,
            allow_network,
        } => run_push(dir, repo, tag, *allow_network, json),
        PublishSovereignCommands::Dataset {
            dir,
            repo,
            tag,
            allow_network,
        } => run_dataset(dir, repo, tag, *allow_network, json),
    }
}

/// Execute `apr publish check --dir <DIR> [--contract PV-PUB-001]`.
pub(crate) fn run_check(dir: &Path, contract: Option<&str>, json: bool) -> Result<(), CliError> {
    let contract_label = validate_contract_filter(contract)?;
    let manifest = load_manifest(dir)?;
    let check = validate_manifest(&manifest).map_err(map_err)?;
    check_no_python_loaders(dir).map_err(map_err)?;
    verify_bundle_artifacts(dir, &manifest)?;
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

/// Execute `apr publish card --dir <DIR> --out <README.md>`.
pub(crate) fn run_card(dir: &Path, out: &Path, json: bool) -> Result<(), CliError> {
    let manifest = load_manifest(dir)?;
    let rendered = ModelCardRenderer::render_verified_card(&manifest).map_err(map_err)?;
    fs::write(out, &rendered).map_err(|e| {
        CliError::ValidationFailed(format!("failed to write {}: {e}", out.display()))
    })?;
    if json {
        let payload = serde_json::json!({
            "repo_id": manifest.repo_id, "out": out.display().to_string(), "bytes": rendered.len(),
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

fn require_verified_readme(dir: &Path, manifest: &PublishManifest) -> Result<(), CliError> {
    let readme = dir.join("README.md");
    let meta = fs::symlink_metadata(&readme).map_err(|_| {
        CliError::ValidationFailed(
            "PV-PUB-002 halt: README.md is required before publishing; run 'apr publish card'"
                .to_string(),
        )
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(CliError::ValidationFailed(
            "PV-PUB-002 halt: README.md must be a regular non-symlink file".to_string(),
        ));
    }
    verify_card_matches(manifest, &read_text(&readme)?).map_err(map_err)
}

fn verify_repo_and_tag(manifest: &PublishManifest, repo: &str, tag: &str) -> Result<(), CliError> {
    if !is_valid_hf_repo_id(repo) {
        return Err(CliError::ValidationFailed(format!(
            "Invalid repo ID '{repo}'. Expected format: org/repo-name"
        )));
    }
    if !is_valid_release_tag(tag) {
        return Err(CliError::ValidationFailed(format!(
            "Invalid immutable release --tag '{tag}'"
        )));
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
        return Err(map_err(PublishError::HubTransport(
            "network Hub upload is not yet wired in APR-PUBLISH-001 Track 0; omit --allow-network for offline dry-run".to_string(),
        )));
    }
    let ledger = PublishLedgerRecord::from_manifest(manifest, "dry-run", true);
    let ledger_path = dir.join("publish-ledger.json");
    let body = ledger.to_json_pretty().map_err(map_err)?;
    fs::write(&ledger_path, &body).map_err(|e| {
        CliError::ValidationFailed(format!("failed to write {}: {e}", ledger_path.display()))
    })?;
    if json {
        println!("{body}");
    } else {
        println!(
            "publish {kind_label} (offline-dry-run): {}@{} -> {}",
            manifest.repo_id,
            manifest.crate_version_tag,
            ledger_path.display()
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
    check_no_python_loaders(dir).map_err(map_err)?;
    let manifest = load_manifest(dir)?;
    if manifest.repo_kind == HubRepoKind::Dataset {
        return Err(CliError::ValidationFailed(
            "PV-PUB-005 halt: dataset repositories must be published via 'apr publish dataset'"
                .to_string(),
        ));
    }
    verify_repo_and_tag(&manifest, repo, tag)?;
    validate_manifest(&manifest).map_err(map_err)?;
    verify_bundle_artifacts(dir, &manifest)?;
    require_verified_readme(dir, &manifest)?;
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
    verify_bundle_artifacts(dir, &manifest)?;
    require_verified_readme(dir, &manifest)?;
    finalize_publish(dir, &manifest, "dataset", allow_network, json)
}

#[cfg(test)]
#[path = "publish_sovereign_tests.rs"]
mod tests;
