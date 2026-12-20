//! #8971 PV-1.wire: `pv style` — scaffold and validate natural-entity contract styles.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use provable_contracts::dockerfile_verifier::verify_dockerfile;
use provable_contracts::entity_style::{validate_entity_yaml, EntityStyle};
use provable_contracts::finetune_recipe_verifier::verify_finetune_recipe;
use provable_contracts::shader_verifier::verify_wgsl_shader;

/// Arguments for `pv style` (#8971 PV-1.wire).
#[derive(Args, Debug, Clone)]
pub struct StyleArgs {
    #[command(subcommand)]
    pub action: StyleAction,
}

/// Actions supported by `pv style`.
#[derive(Subcommand, Debug, Clone)]
pub enum StyleAction {
    /// List supported natural-entity styles and their required sections
    List,
    /// Render a minimal valid YAML scaffold for an entity style
    Scaffold {
        #[arg(long)]
        style: String,
        id: String,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Validate a YAML contract file against an entity style
    Validate {
        #[arg(long)]
        style: String,
        file: PathBuf,
        /// Optional on-disk artifact to verify with Tier 1 static verifier (e.g. Dockerfile)
        #[arg(long)]
        artifact: Option<PathBuf>,
    },
}

fn parse_style(raw: &str) -> Result<EntityStyle, Box<dyn std::error::Error>> {
    EntityStyle::parse(raw).ok_or_else(|| {
        let valid: Vec<&str> = EntityStyle::ALL.iter().map(|s| s.as_str()).collect();
        format!(
            "unknown entity style `{raw}`; expected: {}",
            valid.join(", ")
        )
        .into()
    })
}

fn verify_style_artifact(
    parsed: EntityStyle,
    artifact: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    match parsed {
        EntityStyle::Dockerfile => {
            let report = verify_dockerfile(&std::fs::read_to_string(artifact)?);
            if !report.passed {
                return Err(format!(
                    "dockerfile artifact `{}` failed Tier 1 verification: {}",
                    artifact.display(),
                    report.violations.join("; "),
                )
                .into());
            }
            Ok(())
        }
        EntityStyle::Shader => {
            let report = verify_wgsl_shader(&std::fs::read_to_string(artifact)?);
            if !report.passed {
                return Err(format!(
                    "shader artifact `{}` failed Tier 1 verification: {}",
                    artifact.display(),
                    report.violations.join("; "),
                )
                .into());
            }
            Ok(())
        }
        EntityStyle::FinetuneRecipe => {
            let report = verify_finetune_recipe(&std::fs::read_to_string(artifact)?);
            if !report.passed {
                return Err(format!(
                    "finetune-recipe artifact `{}` failed Tier 1 verification: {}",
                    artifact.display(),
                    report.violations.join("; "),
                )
                .into());
            }
            Ok(())
        }
        _ => Err(format!(
            "--artifact verification is not supported for entity style `{}`",
            parsed.as_str()
        )
        .into()),
    }
}

/// Execute `pv style`.
pub fn run(args: &StyleArgs) -> Result<(), Box<dyn std::error::Error>> {
    match &args.action {
        StyleAction::List => {
            for s in EntityStyle::ALL {
                println!("{}: {}", s.as_str(), s.required_sections().join(", "));
            }
        }
        StyleAction::Scaffold { style, id, output } => {
            if id.trim().is_empty() {
                return Err("contract id must not be empty".into());
            }
            let yaml = parse_style(style)?.scaffold_yaml(id);
            match output {
                Some(p) => {
                    let mut file = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(p)
                        .map_err(|e| {
                            format!("refusing to write scaffold to {}: {e}", p.display())
                        })?;
                    file.write_all(yaml.as_bytes())?;
                    println!("Scaffolded `{style}` contract: {}", p.display());
                }
                None => print!("{yaml}"),
            }
        }
        StyleAction::Validate {
            style,
            file,
            artifact,
        } => {
            let parsed = parse_style(style)?;
            let verdict = validate_entity_yaml(parsed, &std::fs::read_to_string(file)?);
            if !verdict.passed {
                return Err(format!(
                    "entity style `{}` validation failed for {}: missing=[{}], errors=[{}]",
                    parsed.as_str(),
                    file.display(),
                    verdict.missing_sections.join(", "),
                    verdict.errors.join("; "),
                )
                .into());
            }
            if let Some(art) = artifact {
                verify_style_artifact(parsed, art)?;
            }
            println!("PASS: {} matches entity style `{style}`", file.display());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "style_tests.rs"]
mod tests;
