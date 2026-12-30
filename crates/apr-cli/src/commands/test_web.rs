//! `apr test web <config>` — browser control-coverage runner (#9887).
//!
//! Delegates to `aprender-test-lib::web_controls` (`UxCoverageTracker` + headless Chrome).

use crate::error::{CliError, Result};
use apr_test::web_controls::{run_web_controls, WebControlsReport, WebTestConfig};
use std::path::Path;

/// Run `apr test web <config>` and print either JSON or human-readable output.
pub fn run(config_path: &Path, json: bool) -> Result<()> {
    let config = WebTestConfig::from_file(config_path)
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| CliError::ValidationFailed(format!("failed to create tokio runtime: {e}")))?;

    let report = rt
        .block_on(run_web_controls(&config))
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;

    emit_report(&report, json)?;

    if !report.passed {
        return Err(CliError::ValidationFailed(report.failures.join("; ")));
    }
    Ok(())
}

/// Render a [`WebControlsReport`] as JSON or concise human text.
pub fn emit_report(report: &WebControlsReport, json: bool) -> Result<()> {
    if json {
        let out = serde_json::to_string_pretty(report)
            .map_err(|e| CliError::ValidationFailed(format!("json encode failed: {e}")))?;
        println!("{out}");
        return Ok(());
    }
    for vp in &report.viewports {
        if vp.no_controls {
            println!(
                "FAIL  {} ({} {}x{}): 0 controls (0.0% — does not count as 100%)",
                vp.page, vp.viewport, vp.width, vp.height
            );
        } else {
            let tag = if vp.passed { "PASS" } else { "FAIL" };
            println!(
                "{tag}  {} ({} {}x{}): {}/{} effective controls ({:.1}%)",
                vp.page,
                vp.viewport,
                vp.width,
                vp.height,
                vp.effective_controls,
                vp.total_controls,
                vp.coverage_pct
            );
            for bad in &vp.unused_or_inert {
                println!("      unused/inert: {bad}");
            }
        }
    }
    Ok(())
}
