//! The closed generator set: every derived byte comes from a file in the repository.

use std::collections::BTreeSet;
use std::path::Path;

use provable_contracts::ontology::extract::{claims, readme};
use serde_json::Value;

use super::spec::{read, under, Block, Generator};
use crate::readme_cmd;

/// What the generators read, measured once per run.
pub struct Inputs<'a> {
    pub root: &'a Path,
    meta: Result<Value, String>,
}

/// `cargo metadata --no-deps --offline`: manifests only, no build and no network.
fn cargo_metadata(root: &Path) -> Result<Value, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let out = std::process::Command::new(cargo)
        .args([
            "metadata",
            "--no-deps",
            "--offline",
            "--format-version",
            "1",
        ])
        .current_dir(root)
        .output()
        .map_err(|e| format!("cargo metadata: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!("cargo metadata: {err}"));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("cargo metadata: {e}"))
}

fn text_of<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

/// One Markdown table cell.
fn cell(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

fn need<'a>(v: Option<&'a String>, what: &str) -> Result<&'a str, String> {
    v.map(String::as_str)
        .ok_or_else(|| format!("`{what}` is required"))
}

impl<'a> Inputs<'a> {
    pub fn new(root: &'a Path) -> Self {
        Self {
            root,
            meta: cargo_metadata(root),
        }
    }

    fn packages(&self) -> Result<&Vec<Value>, String> {
        let m = self.meta.as_ref().map_err(Clone::clone)?;
        m.get("packages")
            .and_then(Value::as_array)
            .ok_or_else(|| "cargo metadata: no packages".to_string())
    }

    /// The package whose manifest is `<root>/Cargo.toml`.
    fn root_package(&self) -> Result<&Value, String> {
        let want = self
            .meta
            .as_ref()
            .map(|m| Path::new(text_of(m, "workspace_root")).join("Cargo.toml"))
            .map_err(Clone::clone)?;
        self.packages()?
            .iter()
            .find(|p| Path::new(text_of(p, "manifest_path")) == want)
            .ok_or_else(|| "the root Cargo.toml has no [package]".to_string())
    }

    /// A blob link, absolute so the same bytes work on crates.io and in `docs/readme/crate.md`.
    fn link(&self, rel: &str) -> Result<String, String> {
        under(self.root, rel)?
            .is_file()
            .then_some(())
            .ok_or_else(|| format!("no such file: {rel}"))?;
        let repo = text_of(self.root_package()?, "repository");
        Ok(format!("{}/blob/HEAD/{rel}", repo.trim_end_matches('/')))
    }

    fn frontmatter(&self, b: &Block) -> Result<String, String> {
        let entry = b.entrypoints.clone().unwrap_or_default().join(", ");
        let mut out = format!(
            "---\nschema_version: \"{}\"\nkind: {}\nentrypoints: [{entry}]\n",
            b.schema_version.as_deref().unwrap_or("1.0"),
            need(b.doc_kind.as_ref(), "doc_kind")?,
        );
        if let Some(n) = readme::census_n(&self.root.join("contracts")) {
            out.push_str(&format!("contract_count: {n}\n"));
        }
        out.push_str("---");
        Ok(out)
    }

    fn cargo_meta(&self, b: &Block) -> Result<String, String> {
        let p = self.root_package()?;
        let name = text_of(p, "name");
        match need(b.field.as_ref(), "field")? {
            "title" => Ok(format!("# {name}\n\n{}", text_of(p, "description"))),
            "install" => {
                let note = b
                    .comment
                    .as_ref()
                    .map_or_else(String::new, |c| format!("  # {c}"));
                Ok(format!("```console\ncargo install {name}{note}\n```"))
            }
            other => Err(format!("cargo-meta field is title or install, not {other}")),
        }
    }

    fn workspace_members(&self, b: &Block) -> Result<String, String> {
        let mut rows: Vec<(&str, &str, &str)> = self
            .packages()?
            .iter()
            .map(|p| {
                (
                    text_of(p, "name"),
                    text_of(p, "version"),
                    text_of(p, "description"),
                )
            })
            .collect();
        rows.sort_unstable();
        let versions = b.versions == Some(true);
        let mut out = format!(
            "| Metric | Count |\n|---|---|\n| Workspace crates | **{}** workspace crates |\n\n",
            rows.len()
        );
        out.push_str(if versions {
            "| Crate | Version | Description |\n|---|---|---|"
        } else {
            "| Crate | Description |\n|---|---|"
        });
        for (n, v, d) in rows {
            let v = if versions {
                format!(" {v} |")
            } else {
                String::new()
            };
            out.push_str(&format!("\n| `{n}` |{v} {} |", cell(d)));
        }
        Ok(out)
    }

    /// Each selected command must be a `run:` line of a merge-path workflow, with no expression in it.
    fn ci_commands(&self, b: &Block) -> Result<String, String> {
        let select = b.select.clone().unwrap_or_default();
        if select.is_empty() {
            return Err("`select` must name at least one CI command".into());
        }
        let ci: BTreeSet<String> = claims::ci_run_lines(self.root);
        let bad: Vec<&str> = select
            .iter()
            .filter(|c| c.contains("${{") || c.contains('\n') || !ci.contains(c.as_str()))
            .map(String::as_str)
            .collect();
        if !bad.is_empty() {
            return Err(format!("no merge-path workflow runs: {}", bad.join("; ")));
        }
        Ok(format!("```bash\n{}\n```", select.join("\n")))
    }

    fn make_targets(&self, b: &Block) -> Result<String, String> {
        let text = read(self.root, "Makefile")?;
        let all: Vec<(&str, &str)> = text.lines().filter_map(make_target).collect();
        let picked: Vec<(&str, &str)> = match &b.select {
            None => all,
            Some(want) => want
                .iter()
                .map(|w| {
                    all.iter()
                        .find(|(t, _)| t == w)
                        .copied()
                        .ok_or_else(|| format!("Makefile has no `## ` target {w}"))
                })
                .collect::<Result<_, _>>()?,
        };
        if picked.is_empty() {
            return Err("Makefile has no `## ` target".into());
        }
        let mut out = "| Target | What it does |\n|---|---|".to_string();
        for (t, d) in picked {
            out.push_str(&format!("\n| `make {t}` | {} |", cell(d)));
        }
        Ok(out)
    }

    /// The walked count, inside the markers `scripts/readme_sync.sh` and `pv-readme` maintain.
    fn contracts_count(&self) -> Result<String, String> {
        let n = readme_cmd::walked_count(&self.root.join("contracts")).map_err(|r| r.what)?;
        Ok(format!(
            "The tree carries **{START}{n}{END}** provable contracts under `contracts/`."
        ))
    }

    fn license(&self, b: &Block) -> Result<String, String> {
        let id = text_of(self.root_package()?, "license");
        let file = need(b.license_file.as_ref(), "license_file")?;
        Ok(format!("{id}. See [{file}]({}).", self.link(file)?))
    }

    fn badges(&self, b: &Block) -> Result<String, String> {
        let p = self.root_package()?;
        let (name, repo) = (
            text_of(p, "name"),
            text_of(p, "repository").trim_end_matches('/'),
        );
        let mut out = Vec::new();
        for w in b.workflows.iter().flatten() {
            let rel = format!(".github/workflows/{w}");
            read(self.root, &rel)?;
            out.push(format!(
                "[![{w}]({repo}/actions/workflows/{w}/badge.svg)]({repo}/actions/workflows/{w})"
            ));
        }
        if b.crates_io == Some(true) {
            out.push(format!(
                "[![crates.io](https://img.shields.io/crates/v/{name}.svg)](https://crates.io/crates/{name})"
            ));
            out.push(format!(
                "[![docs.rs](https://docs.rs/{name}/badge.svg)](https://docs.rs/{name})"
            ));
        }
        if let Some(f) = &b.license_file {
            let id = text_of(p, "license").replace('-', "--").replace(' ', "%20");
            out.push(format!(
                "[![license](https://img.shields.io/badge/license-{id}-blue.svg)]({})",
                self.link(f)?
            ));
        }
        Ok(out.join("\n"))
    }

    /// The verbs table of the committed `<bin> --help` snapshot (pinned by the repo's own tests).
    fn cli_help(&self, b: &Block) -> Result<String, String> {
        let bin = need(b.bin.as_ref(), "bin")?;
        let rel = format!("docs/readme/help/{bin}.txt");
        let all = help_verbs(&read(self.root, &rel)?);
        if all.is_empty() {
            return Err(format!("{rel} lists no commands"));
        }
        let total = all.len();
        let verbs: Vec<(String, String)> = all.into_iter().filter(|(v, _)| v != "help").collect();
        if verbs.is_empty() {
            return Err(format!("{rel} lists no commands besides `help`"));
        }
        let mut out = format!(
            "`{bin} --help` lists **{total}** commands (**{}** excluding `help`).\n\n| Command | What it does |\n|---|---|",
            verbs.len()
        );
        for (v, d) in verbs {
            out.push_str(&format!("\n| `{bin} {v}` | {} |", cell(&d)));
        }
        Ok(out)
    }

    /// A file verbatim in a fence, or (with `region`) the bytes between its `<REGION>_START`/`_END` markers.
    fn example(&self, b: &Block) -> Result<String, String> {
        let rel = need(b.path.as_ref(), "path")?;
        let text = read(self.root, rel)?;
        match &b.region {
            Some(m) => region(&text, m).ok_or_else(|| format!("{rel} has no {m} region")),
            None => Ok(format!(
                "```{}\n{}\n```",
                b.lang.as_deref().unwrap_or("text"),
                text.trim_end()
            )),
        }
    }

    /// The bytes of one derived block, without its heading.
    pub fn generate(&self, g: Generator, b: &Block) -> Result<String, String> {
        match g {
            Generator::Frontmatter => self.frontmatter(b),
            Generator::CargoMeta => self.cargo_meta(b),
            Generator::WorkspaceMembers => self.workspace_members(b),
            Generator::CiCommands => self.ci_commands(b),
            Generator::MakeTargets => self.make_targets(b),
            Generator::ContractsCount => self.contracts_count(),
            Generator::License => self.license(b),
            Generator::Badges => self.badges(b),
            Generator::CliHelp => self.cli_help(b),
            Generator::Example => self.example(b),
        }
    }
}

pub const START: &str = "<!-- CONTRACT_COUNT_START -->";
pub const END: &str = "<!-- CONTRACT_COUNT_END -->";

/// `name: deps ## description`.
fn make_target(line: &str) -> Option<(&str, &str)> {
    let (head, desc) = line.split_once("## ")?;
    let (name, _) = head.split_once(':')?;
    let ok = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        && !name.starts_with('.');
    ok.then(|| (name, desc.trim()))
}

/// The rows of a clap `Commands:` section, wrapped descriptions joined.
pub fn help_verbs(help: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let rows = help
        .lines()
        .skip_while(|l| l.trim_end() != "Commands:")
        .skip(1)
        .take_while(|l| l.starts_with("  "));
    for l in rows {
        if l.starts_with("   ") {
            if let Some((_, d)) = out.last_mut() {
                d.push(' ');
                d.push_str(l.trim());
            }
        } else {
            let (v, d) = l.trim().split_once(' ').unwrap_or((l.trim(), ""));
            out.push((v.to_string(), d.trim().to_string()));
        }
    }
    out
}

/// The marked region of `text`, both marker lines included.
fn region(text: &str, marker: &str) -> Option<String> {
    let (open, close) = (format!("<!-- {marker}_START"), format!("<!-- {marker}_END"));
    let from = text.find(&open)?;
    let tail = &text[from..];
    let end = tail.find(&close)?;
    let stop = end + tail[end..].find("-->")? + 3;
    Some(tail[..stop].to_string())
}
