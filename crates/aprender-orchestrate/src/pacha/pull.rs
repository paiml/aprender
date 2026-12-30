//! Pacha Pull Command
//!
//! Handles downloading models from the registry or HuggingFace.

// ============================================================================
// PACHA-CLI-003: Pull Command
// ============================================================================

/// Execute the pull command to download a model
pub fn cmd_pull(_model: &str, _force: bool, _quant: Option<&str>) -> anyhow::Result<()> {
    anyhow::bail!(
        "pacha pull is not implemented: no pacha model fetcher is connected; use `apr pull` instead"
    )
}
