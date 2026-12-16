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
mod tests {
    use super::*;

    #[test]
    fn pv1_wire_all_styles_scaffold_and_validate_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        run(&StyleArgs {
            action: StyleAction::List,
        })
        .expect("list succeeds");
        for s in EntityStyle::ALL {
            let out = dir.path().join(format!("{}.yaml", s.as_str()));
            let style = s.as_str().to_string();
            let scaffold = StyleAction::Scaffold {
                style: style.clone(),
                id: "demo-v1".into(),
                output: Some(out.clone()),
            };
            run(&StyleArgs { action: scaffold }).expect("scaffold succeeds");
            run(&StyleArgs {
                action: StyleAction::Validate { style, file: out },
            })
            .expect("validate succeeds");
        }
    }

    #[test]
    fn pv1_wire_unknown_style_and_invalid_yaml_fail_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bad_style = StyleAction::Scaffold {
            style: "bogus".into(),
            id: "x-v1".into(),
            output: None,
        };
        let err = run(&StyleArgs { action: bad_style }).expect_err("unknown style must fail");
        assert!(
            err.to_string().contains("unknown entity style") && err.to_string().contains("bogus")
        );

        let incomplete = dir.path().join("incomplete.yaml");
        std::fs::write(&incomplete, "metadata:\n  id: bad\n  kind: cli\n").expect("write");
        let err = run(&StyleArgs {
            action: StyleAction::Validate {
                style: "cli".into(),
                file: incomplete,
            },
        })
        .expect_err("missing sections must fail");
        assert!(err.to_string().contains("validation failed") && err.to_string().contains("flags"));

        let not_map = dir.path().join("list.yaml");
        std::fs::write(&not_map, "- not-a-mapping\n").expect("write");
        let err = run(&StyleArgs {
            action: StyleAction::Validate {
                style: "cli".into(),
                file: not_map,
            },
        })
        .expect_err("non-mapping must fail");
        assert!(err.to_string().contains("mapping"));
    }

    #[test]
    fn pv1_wire_scaffold_refuses_to_overwrite_existing_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let existing = dir.path().join("ex.yaml");
        let sentinel = "# sentinel-original-content\n";
        std::fs::write(&existing, sentinel).expect("seed existing file");

        let err = run(&StyleArgs {
            action: StyleAction::Scaffold {
                style: "cli".into(),
                id: "demo-v1".into(),
                output: Some(existing.clone()),
            },
        })
        .expect_err("existing output path must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("ex.yaml"),
            "error must name existing file, got: {msg}"
        );
        let after = std::fs::read_to_string(&existing).expect("read existing file");
        assert_eq!(after, sentinel, "existing file must remain untouched");
    }
}
