//! `docs/readme/README.spec.yaml`: the ordered blocks a README is rendered from.

use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use super::Refusal;

pub const SPEC: &str = "docs/readme/README.spec.yaml";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub schema: u32,
    pub blocks: Vec<Block>,
}

/// The closed generator set (README-001 §3). A name outside it is a parse error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Generator {
    Frontmatter,
    CargoMeta,
    WorkspaceMembers,
    CiCommands,
    MakeTargets,
    ContractsCount,
    License,
    Badges,
    CliHelp,
    Example,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    Derived,
    Prose,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub id: String,
    pub kind: Option<Kind>,
    pub generator: Option<Generator>,
    /// `## <heading>` written above a derived block.
    pub heading: Option<String>,
    // prose
    pub file: Option<String>,
    pub owner: Option<String>,
    pub reviewed: Option<String>,
    pub max_words: Option<usize>,
    // generator inputs
    pub field: Option<String>,
    pub comment: Option<String>,
    pub schema_version: Option<String>,
    pub doc_kind: Option<String>,
    pub entrypoints: Option<Vec<String>>,
    pub select: Option<Vec<String>>,
    pub workflows: Option<Vec<String>>,
    pub license_file: Option<String>,
    pub crates_io: Option<bool>,
    pub bin: Option<String>,
    pub path: Option<String>,
    pub lang: Option<String>,
    pub region: Option<String>,
    pub versions: Option<bool>,
}

impl Block {
    pub fn is_prose(&self) -> bool {
        self.kind == Some(Kind::Prose)
    }
}

/// `rel` joined under `root`; a path that leaves the repository is refused.
pub fn under(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
    {
        Ok(root.join(p))
    } else {
        Err(format!("path leaves the repository: {rel}"))
    }
}

/// `<root>/<rel>` as text, the error naming `rel`.
pub fn read(root: &Path, rel: &str) -> Result<String, String> {
    std::fs::read_to_string(under(root, rel)?).map_err(|e| format!("cannot read {rel}: {e}"))
}

fn check_block(b: &Block) -> Result<(), String> {
    match b.kind {
        Some(Kind::Derived) if b.generator.is_some() => Ok(()),
        Some(Kind::Prose) => {
            let dated = b.reviewed.as_deref().and_then(super::day_number).is_some();
            if b.file.is_some() && b.owner.is_some() && dated {
                Ok(())
            } else {
                Err(format!(
                    "prose block {} needs file, owner and reviewed: YYYY-MM-DD",
                    b.id
                ))
            }
        }
        _ => Err(format!(
            "block {} is neither derived-with-generator nor prose",
            b.id
        )),
    }
}

/// The parsed spec. Anything wrong with it is unmeasured (exit 2).
pub fn load(root: &Path) -> Result<Spec, Refusal> {
    let text = read(root, SPEC).map_err(Refusal::unmeasured)?;
    let spec: Spec =
        serde_saphyr::from_str(&text).map_err(|e| Refusal::unmeasured(format!("{SPEC}: {e}")))?;
    if spec.schema != 1 {
        return Err(Refusal::unmeasured(format!(
            "{SPEC}: schema {} unknown",
            spec.schema
        )));
    }
    for b in &spec.blocks {
        check_block(b).map_err(|e| Refusal::unmeasured(format!("{SPEC}: {e}")))?;
    }
    Ok(spec)
}
