//! `apr comply`, `apr score`, and `apr test bundle` (`apr probar bundle`) handlers (`APR-SHARE-VERIFY-001`).

#![deny(clippy::unwrap_used)]
#![deny(clippy::disallowed_methods)]

use std::path::{Path, PathBuf};
use std::process::Command;

use aprender_share_verify::{
    check_svg_brand_safety, contains_banned_proven_word, find_satd, render_badge,
    resolve_bundle_layout, verify_bundle, BadgeInput, BadgeTheme, VerifyOptions,
};
use clap::ValueEnum;

use crate::error::{CliError, Result};

/// Output format for `apr comply`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplyFormat {
    /// Human-readable compliance and gate summary table
    Table,
    /// Machine-readable JSON report
    Json,
    /// SARIF v2.1.0 diagnostic report
    Sarif,
}

/// Theme selector for `apr score --badge`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadgeThemeArg {
    /// Interactive PAIML Obsidian palette (`#0a0a0a`, `#ffb000`, `#6bd968`, `#ff5d3b`)
    Obsidian,
    /// Midnight-Navy palette (`#0c1224`, `#f5c443`, `#22c55e`, `#f97316`)
    Midnight,
}

impl From<BadgeThemeArg> for BadgeTheme {
    fn from(value: BadgeThemeArg) -> Self {
        match value {
            BadgeThemeArg::Obsidian => Self::Obsidian,
            BadgeThemeArg::Midnight => Self::Midnight,
        }
    }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Run `apr comply <target> [--strict] [--format table|json|sarif] [--lcov <lcov.info>]`.
pub(crate) fn run_comply(
    target: &Path,
    strict: bool,
    format: ComplyFormat,
    json_global: bool,
    lcov: Option<&Path>,
) -> Result<()> {
    let options = VerifyOptions {
        strict,
        lcov_path: lcov.map(Path::to_path_buf),
        ..VerifyOptions::default()
    };
    let report = verify_bundle(target, &options);
    let effective = if json_global {
        ComplyFormat::Json
    } else {
        format
    };
    match effective {
        ComplyFormat::Table => print!("{}", report.format_table()),
        ComplyFormat::Json => {
            let json = serde_json::to_string_pretty(&report)
                .map_err(|e| CliError::Aprender(format!("JSON serialization failed: {e}")))?;
            emitln!("{json}");
        }
        ComplyFormat::Sarif => {
            let sarif = report.format_sarif();
            emitln!("{sarif}");
        }
    }

    if report.comply_passed {
        Ok(())
    } else {
        let failed = report.gates.iter().filter(|g| !g.passed).count();
        Err(CliError::Aprender(format!(
            "COMPLY FAIL for `{}` ({failed} gate(s) failed, grade {}, score 0/100)",
            report.slug,
            report.grade.as_str()
        )))
    }
}

/// Run `apr score <target> [--badge <out.svg>] [--theme obsidian|midnight] [--attestation <out.json>] [--min-score <0..100>] [--lcov <lcov.info>]`.
pub(crate) fn run_score(
    target: &Path,
    badge: Option<&Path>,
    theme: BadgeThemeArg,
    attestation: Option<&Path>,
    min_score: Option<u8>,
    lcov: Option<&Path>,
    json_global: bool,
) -> Result<()> {
    let options = VerifyOptions {
        strict: false,
        lcov_path: lcov.map(Path::to_path_buf),
        ..VerifyOptions::default()
    };
    let report = verify_bundle(target, &options);
    let badge_theme = BadgeTheme::from(theme);

    let pending_badge = if let Some(badge_path) = badge {
        let svg = render_badge(&BadgeInput {
            slug: &report.slug,
            grade: report.grade,
            score: report.score,
            proof_tier: &report.proof_tier,
            passed: report.comply_passed,
            theme: badge_theme,
        });
        check_svg_brand_safety(&svg, badge_theme).map_err(CliError::Aprender)?;
        Some((badge_path, svg))
    } else {
        None
    };

    let pending_attestation = if let Some(att_path) = attestation {
        let att = report.attestation.as_ref().ok_or_else(|| {
            CliError::ValidationFailed(
                "cannot write attestation.json: bundle manifest failed to load".to_string(),
            )
        })?;
        Some((att_path, format!("{}\n", att.to_json_pretty())))
    } else {
        None
    };

    if json_global {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| CliError::Aprender(format!("JSON serialization failed: {e}")))?;
        emitln!("{json}");
    } else {
        println!(
            "SCORE: {} | grade={} | score={}/100 | tier={} | coverage_verified={}",
            report.slug,
            report.grade.as_str(),
            report.score,
            report.proof_tier,
            report.coverage_verified
        );
    }

    if !report.comply_passed {
        return Err(CliError::Aprender(format!(
            "score capped at 0 (grade F) for `{}` because compliance gates failed",
            report.slug
        )));
    }
    if let Some(min) = min_score {
        if report.score < min {
            return Err(CliError::Aprender(format!(
                "score {}/100 is below --min-score {min}",
                report.score
            )));
        }
    }

    if let Some((badge_path, svg)) = pending_badge {
        ensure_parent_dir(badge_path)?;
        std::fs::write(badge_path, svg)?;
    }
    if let Some((att_path, body)) = pending_attestation {
        ensure_parent_dir(att_path)?;
        std::fs::write(att_path, body)?;
    }
    Ok(())
}

fn validate_playbook_yaml(path: &Path) -> Result<()> {
    if !path.is_file() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    let raw = std::fs::read_to_string(path)?;
    if let Some(marker) = find_satd(&raw) {
        return Err(CliError::InvalidInput(format!(
            "playbook `{}` contains SATD marker `{marker}`",
            path.display()
        )));
    }
    if contains_banned_proven_word(&raw) {
        return Err(CliError::InvalidInput(format!(
            "playbook `{}` contains forbidden word `proven`",
            path.display()
        )));
    }
    let parsed: serde_json::Value = serde_saphyr::from_str_with_options(
        &raw,
        serde_saphyr::options! {
            strict_booleans: true,
            merge_keys: serde_saphyr::MergeKeyPolicy::AsOrdinary,
            emit_comments: false,
            reject_non_finite_typeless_float: false,
        },
    )
    .map_err(|e| {
        CliError::InvalidInput(format!("invalid playbook YAML `{}`: {e}", path.display()))
    })?;

    let obj = parsed.as_object().ok_or_else(|| {
        CliError::InvalidInput(format!(
            "playbook `{}` must be a YAML mapping",
            path.display()
        ))
    })?;
    let has_entries = ["steps", "assertions", "checks"].iter().any(|k| {
        obj.get(*k)
            .and_then(serde_json::Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
    });
    if !has_entries {
        return Err(CliError::InvalidInput(format!(
            "playbook `{}` must contain non-empty `steps`, `assertions`, or `checks`",
            path.display()
        )));
    }
    Ok(())
}

fn find_in_path_env(path_var: Option<&std::ffi::OsStr>, names: &[&str]) -> Option<PathBuf> {
    let raw = path_var?;
    for dir in std::env::split_paths(raw) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn run_browser_runner(
    target: &Path,
    playbook: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Result<()> {
    let probador = find_in_path_env(path_env, &["probador"]);
    let chrome = find_in_path_env(
        path_env,
        &["google-chrome", "chromium", "chromium-browser", "chrome"],
    );
    let mut missing = Vec::new();
    if probador.is_none() {
        missing.push("probador");
    }
    if chrome.is_none() {
        missing.push("headless Chrome/Chromium");
    }
    let (Some(probador_bin), Some(_chrome_bin)) = (probador, chrome) else {
        return Err(CliError::NotMeasured(format!(
            "browser check requested but {} absent from PATH",
            missing.join(" and ")
        )));
    };

    let layout = resolve_bundle_layout(target).map_err(CliError::InvalidInput)?;
    let status = Command::new(&probador_bin)
        .args(["score", "--live"])
        .arg(&layout.root_dir)
        .status()
        .map_err(CliError::Io)?;
    if !status.success() {
        return Err(CliError::Aprender(format!(
            "probador score --live exited with status {:?}",
            status.code()
        )));
    }
    if let Some(pb) = playbook {
        let pb_status = Command::new(&probador_bin)
            .arg("playbook")
            .arg(pb)
            .status()
            .map_err(CliError::Io)?;
        if !pb_status.success() {
            return Err(CliError::Aprender(format!(
                "probador playbook exited with status {:?}",
                pb_status.code()
            )));
        }
    }
    Ok(())
}

/// Run `apr test bundle <target> [--playbook <file.yaml>] [--browser]` (and `apr probar bundle`).
pub(crate) fn run_test_bundle(
    target: &Path,
    playbook: Option<&Path>,
    browser: bool,
    json_global: bool,
) -> Result<()> {
    let report = verify_bundle(target, &VerifyOptions::default());
    if !report.comply_passed {
        let failed = report.gates.iter().filter(|g| !g.passed).count();
        return Err(CliError::Aprender(format!(
            "bundle `{}` failed compliance gates ({failed} failed)",
            report.slug
        )));
    }

    if let Some(pb) = playbook {
        validate_playbook_yaml(pb)?;
    }

    if browser {
        run_browser_runner(target, playbook, std::env::var_os("PATH").as_deref())?;
    }

    if json_global {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| CliError::Aprender(format!("JSON serialization failed: {e}")))?;
        emitln!("{json}");
    } else {
        println!(
            "TEST BUNDLE: PASS | slug={} | grade={} | score={}/100 | browser={}",
            report.slug,
            report.grade.as_str(),
            report.score,
            if browser { "measured" } else { "in-process" }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_browser_runner_fails_closed_with_exit_code_2() {
        let empty_path = tempfile::tempdir().expect("tmp");
        let err = run_browser_runner(empty_path.path(), None, Some(empty_path.path().as_os_str()))
            .expect_err("must fail closed");
        assert_eq!(err.exit_code_value(), 2, "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn browser_runner_invokes_probador_comply_check_and_playbook() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().expect("tmp");
        let bin_dir = tmp.path().join("bin");
        std::fs::create_dir_all(&bin_dir).expect("mkdir");
        let log_file = tmp.path().join("probador.log");

        let probador = bin_dir.join("probador");
        std::fs::write(
            &probador,
            format!(
                "#!/bin/sh\necho \"$@\" >> \"{}\"\nexit 0\n",
                log_file.display()
            ),
        )
        .expect("write probador");
        std::fs::set_permissions(&probador, std::fs::Permissions::from_mode(0o755))
            .expect("chmod probador");

        let chrome = bin_dir.join("chromium");
        std::fs::write(&chrome, "#!/bin/sh\nexit 0\n").expect("write chrome");
        std::fs::set_permissions(&chrome, std::fs::Permissions::from_mode(0o755))
            .expect("chmod chrome");

        let pb = tmp.path().join("playbook.yaml");
        std::fs::write(&pb, "steps:\n  - click: ok\n").expect("pb");

        run_browser_runner(tmp.path(), Some(&pb), Some(bin_dir.as_os_str()))
            .expect("probador stub succeeds");
        let recorded = std::fs::read_to_string(&log_file).expect("read log");
        assert!(recorded.contains("score --live"), "{recorded}");
        assert!(recorded.contains("playbook "), "{recorded}");
    }

    #[test]
    fn playbook_validation_rejects_empty_satd_and_proven() {
        let tmp = tempfile::tempdir().expect("tmp");
        let pb = tmp.path().join("pb.yaml");

        std::fs::write(&pb, "steps:\n  - click: '#run'\n").expect("write");
        assert!(validate_playbook_yaml(&pb).is_ok());

        std::fs::write(&pb, "steps: []\n").expect("write");
        assert!(validate_playbook_yaml(&pb).is_err());

        std::fs::write(&pb, "steps:\n  - note: TODO fix\n").expect("write");
        assert!(validate_playbook_yaml(&pb).is_err());

        std::fs::write(&pb, "steps:\n  - note: proven\n").expect("write");
        assert!(validate_playbook_yaml(&pb).is_err());
    }
}
