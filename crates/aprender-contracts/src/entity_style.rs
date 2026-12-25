//! #8971 PV-1: Extensible natural-entity contract styles and typed templates
//! (`kernel`, `dockerfile`, `cli`, `api`, `workflow`, `dataset`, `model-card`,
//! `readme`, `makefile`, `shader`, `finetune-recipe`, `mp4-media`, `webgpu-sim`).
//!
//! Every built-in style defines a non-empty set of required sections and a
//! deterministic YAML scaffold so new contract domains are strictly validated
//! rather than falling back to inert free-form YAML.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;

fn is_yaml_printable(c: char) -> bool {
    let cp = u32::from(c);
    matches!(cp, 0x20..=0x7E | 0xA0..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
        && !matches!(cp, 0x0085 | 0x2028 | 0x2029 | 0xFDD0..=0xFDEF)
        && (cp & 0xFFFF) < 0xFFFE
}

fn escape_yaml_double_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if !is_yaml_printable(c) => {
                let cp = u32::from(c);
                if cp <= 0xFFFF {
                    let _ = write!(out, "\\u{cp:04x}");
                } else {
                    let _ = write!(out, "\\U{cp:08x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Built-in natural-entity contract styles supported by `pv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EntityStyle {
    Kernel,
    Dockerfile,
    Cli,
    Api,
    Workflow,
    Dataset,
    ModelCard,
    Readme,
    Makefile,
    Shader,
    FinetuneRecipe,
    Mp4Media,
    WebgpuSim,
}

impl EntityStyle {
    /// All 13 built-in entity styles in canonical order.
    pub const ALL: [Self; 13] = [
        Self::Kernel,
        Self::Dockerfile,
        Self::Cli,
        Self::Api,
        Self::Workflow,
        Self::Dataset,
        Self::ModelCard,
        Self::Readme,
        Self::Makefile,
        Self::Shader,
        Self::FinetuneRecipe,
        Self::Mp4Media,
        Self::WebgpuSim,
    ];

    /// Canonical kebab-case identifier used in `metadata.kind` and `pv init --style`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::Dockerfile => "dockerfile",
            Self::Cli => "cli",
            Self::Api => "api",
            Self::Workflow => "workflow",
            Self::Dataset => "dataset",
            Self::ModelCard => "model-card",
            Self::Readme => "readme",
            Self::Makefile => "makefile",
            Self::Shader => "shader",
            Self::FinetuneRecipe => "finetune-recipe",
            Self::Mp4Media => "mp4-media",
            Self::WebgpuSim => "webgpu-sim",
        }
    }

    /// Required top-level YAML keys enforced for this entity style.
    #[must_use]
    pub const fn required_sections(self) -> &'static [&'static str] {
        match self {
            Self::Kernel => &["metadata", "equations", "falsification_tests"],
            Self::Dockerfile => &[
                "metadata",
                "base_pin",
                "non_root_user",
                "falsification_tests",
            ],
            Self::Cli => &["metadata", "flags", "exit_codes", "falsification_tests"],
            Self::Api => &[
                "metadata",
                "endpoints",
                "auth_policy",
                "falsification_tests",
            ],
            Self::Workflow => &["metadata", "triggers", "permissions", "falsification_tests"],
            Self::Dataset => &["metadata", "schema_hash", "license", "falsification_tests"],
            Self::ModelCard => &[
                "metadata",
                "base_model",
                "license",
                "receipt_sha256",
                "falsification_tests",
            ],
            Self::Readme => &["metadata", "entity", "equations", "falsification_tests"],
            Self::Makefile => &["metadata", "targets", "shell_policy", "falsification_tests"],
            Self::Shader => &["metadata", "workgroup", "bindings", "falsification_tests"],
            Self::FinetuneRecipe => &[
                "metadata",
                "vram_budget",
                "hyperparams",
                "falsification_tests",
            ],
            Self::Mp4Media => &["metadata", "container", "streams", "falsification_tests"],
            Self::WebgpuSim => &["metadata", "canvas", "invariants", "falsification_tests"],
        }
    }

    /// Canonical [`EntityDomain`](crate::entity_taxonomy::EntityDomain) and [`VerifierTier`](crate::entity_taxonomy::VerifierTier).
    #[must_use]
    #[rustfmt::skip]
    pub fn domain(self) -> crate::entity_taxonomy::EntityDomain { crate::entity_taxonomy::EntityKind::from(self).domain() }
    #[must_use]
    #[rustfmt::skip]
    pub fn tier(self) -> crate::entity_taxonomy::VerifierTier { crate::entity_taxonomy::EntityKind::from(self).tier() }

    /// Parse a kebab-case style string.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "kernel" => Some(Self::Kernel),
            "dockerfile" => Some(Self::Dockerfile),
            "cli" => Some(Self::Cli),
            "api" => Some(Self::Api),
            "workflow" => Some(Self::Workflow),
            "dataset" => Some(Self::Dataset),
            "model-card" => Some(Self::ModelCard),
            "readme" => Some(Self::Readme),
            "makefile" => Some(Self::Makefile),
            "shader" => Some(Self::Shader),
            "finetune-recipe" => Some(Self::FinetuneRecipe),
            "mp4-media" => Some(Self::Mp4Media),
            "webgpu-sim" => Some(Self::WebgpuSim),
            _ => None,
        }
    }

    /// Render a minimal, valid YAML scaffold for `pv init --style <style> <id>`.
    #[must_use]
    pub fn scaffold_yaml(self, contract_id: &str) -> String {
        let quoted_id = escape_yaml_double_quoted(contract_id);
        let mut out = format!(
            "metadata:\n  id: {quoted_id}\n  version: \"1.0.0\"\n  kind: {}\n  domain: {}\n  tier: {}\n",
            self.as_str(),
            self.domain().as_str(),
            self.tier().as_str(),
        );
        for &sec in self.required_sections() {
            if sec == "metadata" {
                continue;
            }
            if sec == "falsification_tests" {
                out.push_str(
                    "falsification_tests:\n  - id: F-001\n    rule: \"replace with falsifiable invariant\"\n    prediction: \"planted violation exits non-zero\"\n",
                );
            } else {
                out.push_str(&format!("{sec}: {{}}\n"));
            }
        }
        out
    }
}

/// Validation verdict for an entity-styled contract YAML document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityStyleValidation {
    pub style: EntityStyle,
    pub passed: bool,
    pub missing_sections: Vec<String>,
    pub errors: Vec<String>,
}

/// True when a YAML value is empty/null/whitespace-only (YAML theater).
fn is_vacuous_value(v: &serde_yaml::Value) -> bool {
    match v {
        serde_yaml::Value::Null => true,
        serde_yaml::Value::String(s) => s.trim().is_empty(),
        serde_yaml::Value::Sequence(seq) => seq.is_empty() || seq.iter().all(is_vacuous_value),
        serde_yaml::Value::Mapping(m) => m.is_empty() || m.values().all(is_vacuous_value),
        serde_yaml::Value::Tagged(t) => is_vacuous_value(&t.value),
        _ => false,
    }
}

/// True when any string leaf contains unfilled scaffold placeholder text.
fn contains_placeholder(v: &serde_yaml::Value) -> bool {
    match v {
        serde_yaml::Value::String(s) => {
            let lo = s.to_ascii_lowercase();
            lo.contains("replace with") || lo.contains("<placeholder>") || lo.trim() == "todo"
        }
        serde_yaml::Value::Sequence(seq) => seq.iter().any(contains_placeholder),
        serde_yaml::Value::Mapping(m) => m.values().any(contains_placeholder),
        serde_yaml::Value::Tagged(t) => contains_placeholder(&t.value),
        _ => false,
    }
}

/// Detect the declared [`EntityStyle`] from `metadata.kind`, if present and recognized.
#[must_use]
pub fn detect_entity_style(yaml: &str) -> Option<EntityStyle> {
    style_of(&serde_yaml::from_str(yaml).ok()?)
}

/// [`detect_entity_style`] of an already parsed document.
pub(crate) fn style_of(doc: &serde_yaml::Value) -> Option<EntityStyle> {
    let serde_yaml::Value::Mapping(map) = doc else {
        return None;
    };
    let kind = map
        .get(serde_yaml::Value::String("metadata".to_string()))?
        .get("kind")?
        .as_str()?;
    EntityStyle::parse(&kind.trim().to_ascii_lowercase())
}

/// Validate a YAML string against its declared [`EntityStyle`].
#[must_use]
pub fn validate_entity_yaml(style: EntityStyle, yaml: &str) -> EntityStyleValidation {
    // `Null` is no mapping either, which is all that is said about a text that does not parse.
    validate_entity(style, &serde_yaml::from_str(yaml).unwrap_or_default())
}

/// [`validate_entity_yaml`] of an already parsed document.
pub(crate) fn validate_entity(
    style: EntityStyle,
    doc: &serde_yaml::Value,
) -> EntityStyleValidation {
    let serde_yaml::Value::Mapping(map) = doc else {
        return EntityStyleValidation {
            style,
            passed: false,
            missing_sections: Vec::new(),
            errors: vec!["contract root must be a valid YAML mapping".to_string()],
        };
    };

    let present: BTreeSet<String> = map
        .keys()
        .filter_map(|k| k.as_str().map(ToString::to_string))
        .collect();
    let missing_sections: Vec<String> = style
        .required_sections()
        .iter()
        .filter(|&&req| !present.contains(req))
        .map(|&s| s.to_string())
        .collect();

    let mut errors = Vec::new();
    let kind_val = map
        .get(serde_yaml::Value::String("metadata".to_string()))
        .and_then(|m| m.get("kind"))
        .and_then(serde_yaml::Value::as_str);
    if kind_val != Some(style.as_str()) {
        errors.push(format!(
            "metadata.kind must be `{}`, got `{}`",
            style.as_str(),
            kind_val.unwrap_or("<missing>")
        ));
    }
    for &req in style.required_sections() {
        if let Some(val) = map.get(serde_yaml::Value::String(req.to_string())) {
            if is_vacuous_value(val) {
                errors.push(format!(
                    "required section `{req}` is empty/null (YAML theater forbidden)"
                ));
            } else if contains_placeholder(val) {
                errors.push(format!(
                    "required section `{req}` contains placeholder text (YAML theater forbidden)"
                ));
            }
        }
    }

    EntityStyleValidation {
        style,
        passed: missing_sections.is_empty() && errors.is_empty(),
        missing_sections,
        errors,
    }
}

#[cfg(test)]
#[path = "entity_style_tests.rs"]
mod tests;
