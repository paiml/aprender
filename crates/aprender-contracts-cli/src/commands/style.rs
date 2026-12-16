//! #8971 PV-1.wire: `pv style` — scaffold and validate natural-entity contract styles.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use clap::{Args, Subcommand};
use provable_contracts::entity_style::{validate_entity_yaml, EntityStyle};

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
        StyleAction::Validate { style, file } => {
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
            println!("PASS: {} matches entity style `{style}`", file.display());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "style_tests.rs"]
mod tests;
