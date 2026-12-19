//! #8971 PV-1: Extensible natural-entity contract styles and typed templates
//! (`kernel`, `dockerfile`, `cli`, `api`, `workflow`, `dataset`, `model-card`).
//!
//! Every built-in style defines a non-empty set of required sections and a
//! deterministic YAML scaffold so new contract domains are strictly validated
//! rather than falling back to inert free-form YAML.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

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
}

impl EntityStyle {
    /// All 7 built-in entity styles in canonical order.
    pub const ALL: [Self; 7] = [
        Self::Kernel,
        Self::Dockerfile,
        Self::Cli,
        Self::Api,
        Self::Workflow,
        Self::Dataset,
        Self::ModelCard,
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
        }
    }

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
            _ => None,
        }
    }

    /// Render a minimal, valid YAML scaffold for `pv init --style <style> <id>`.
    #[must_use]
    pub fn scaffold_yaml(self, contract_id: &str) -> String {
        let quoted_id = escape_yaml_double_quoted(contract_id);
        let mut out = format!(
            "metadata:\n  id: {quoted_id}\n  version: \"1.0.0\"\n  kind: {}\n",
            self.as_str()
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

fn is_vacuous_value(v: &serde_yaml::Value) -> bool {
    match v {
        serde_yaml::Value::Null => true,
        serde_yaml::Value::String(s) => s.trim().is_empty(),
        serde_yaml::Value::Sequence(seq) => seq.is_empty() || seq.iter().all(is_vacuous_value),
        serde_yaml::Value::Mapping(m) => m.is_empty() || m.values().all(is_vacuous_value),
        _ => false,
    }
}

fn contains_placeholder(v: &serde_yaml::Value) -> bool {
    match v {
        serde_yaml::Value::String(s) => {
            let lo = s.to_ascii_lowercase();
            lo.contains("replace with")
                || lo.contains("placeholder")
                || matches!(lo.trim(), "todo" | "tbd" | "fixme")
                || lo.starts_with("todo:")
                || lo.starts_with("tbd:")
                || lo.starts_with("fixme:")
        }
        serde_yaml::Value::Sequence(seq) => seq.iter().any(contains_placeholder),
        serde_yaml::Value::Mapping(m) => m.values().any(contains_placeholder),
        _ => false,
    }
}

/// Artifact-byte binding verification report (`PV-ENT-02`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactBindingReport {
    pub passed: bool,
    pub matched: Vec<(String, String)>,
    pub errors: Vec<String>,
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("artifact is empty (0 bytes): {}", path.display()));
    }
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(format!("{:x}", h.finalize()))
}

fn collect_glob_matches(root: &Path, pat: &str, out: &mut Vec<std::path::PathBuf>) {
    let (dir_rel, file_pat) = match pat.rsplit_once('/') {
        Some((d, f)) => (d, f),
        None => ("", pat),
    };
    let dir = if dir_rel.is_empty() {
        root.to_path_buf()
    } else {
        root.join(dir_rel)
    };
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    let (prefix, suffix) = file_pat.split_once('*').unwrap_or((file_pat, ""));
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.starts_with(prefix)
                    && name.ends_with(suffix)
                    && name.len() >= prefix.len() + suffix.len()
                {
                    out.push(p);
                }
            }
        }
    }
}

fn extract_artifact_specs(map: &serde_yaml::Mapping) -> Vec<String> {
    match map.get(serde_yaml::Value::String("artifact".to_string())) {
        Some(serde_yaml::Value::String(s)) if !s.trim().is_empty() => vec![s.trim().to_string()],
        Some(serde_yaml::Value::Sequence(seq)) => seq
            .iter()
            .filter_map(|i| i.as_str().map(str::trim).filter(|s| !s.is_empty()))
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn resolve_artifact_spec(
    spec: &str,
    workspace_root: &Path,
    canon_root: &Path,
    matched: &mut Vec<(String, String)>,
    errors: &mut Vec<String>,
) {
    let p = Path::new(spec);
    if p.is_absolute()
        || p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        errors.push(format!("artifact path escapes workspace: `{spec}`"));
        return;
    }
    let mut files = Vec::new();
    if spec.contains('*') {
        collect_glob_matches(workspace_root, spec, &mut files);
        files.sort();
    } else if workspace_root.join(p).is_file() {
        files.push(workspace_root.join(p));
    }
    if files.is_empty() {
        errors.push(format!(
            "artifact binding matched 0 on-disk files: `{spec}`"
        ));
        return;
    }
    for f in files {
        match std::fs::canonicalize(&f) {
            Ok(cf) if cf.starts_with(canon_root) => {}
            _ => {
                errors.push(format!("artifact symlink escapes workspace: `{spec}`"));
                continue;
            }
        }
        let rel = f
            .strip_prefix(workspace_root)
            .unwrap_or(&f)
            .to_string_lossy()
            .replace('\\', "/");
        match sha256_file(&f) {
            Ok(digest) => matched.push((rel, digest)),
            Err(e) => errors.push(e),
        }
    }
}

/// Resolve top-level `artifact:` entries against `workspace_root` and SHA-256-hash real bytes.
/// Fails closed on missing `artifact:`, path/symlink traversal, 0-byte files, digest mismatch, or 0 matches.
#[must_use]
pub fn verify_artifact_binding(yaml: &str, workspace_root: &Path) -> ArtifactBindingReport {
    let Ok(serde_yaml::Value::Mapping(map)) = serde_yaml::from_str::<serde_yaml::Value>(yaml)
    else {
        return ArtifactBindingReport {
            passed: false,
            matched: Vec::new(),
            errors: vec!["contract root must be a valid YAML mapping".to_string()],
        };
    };
    let specs = extract_artifact_specs(&map);
    if specs.is_empty() {
        return ArtifactBindingReport {
            passed: false,
            matched: Vec::new(),
            errors: vec!["missing non-empty top-level `artifact:` binding".to_string()],
        };
    }
    let Ok(canon_root) = std::fs::canonicalize(workspace_root) else {
        return ArtifactBindingReport {
            passed: false,
            matched: Vec::new(),
            errors: vec![format!(
                "invalid workspace root: {}",
                workspace_root.display()
            )],
        };
    };
    let (mut matched, mut errors) = (Vec::new(), Vec::new());
    for spec in &specs {
        resolve_artifact_spec(spec, workspace_root, &canon_root, &mut matched, &mut errors);
    }
    if let Some(expected) = map
        .get(serde_yaml::Value::String("artifact_sha256".to_string()))
        .and_then(serde_yaml::Value::as_str)
    {
        for (rel, got) in &matched {
            if got != expected.trim() {
                errors.push(format!(
                    "digest mismatch for `{rel}`: expected {expected}, got {got}"
                ));
            }
        }
    }
    ArtifactBindingReport {
        passed: errors.is_empty() && !matched.is_empty(),
        matched,
        errors,
    }
}

/// Validate a YAML string against its declared [`EntityStyle`] (rejects YAML theater).
#[must_use]
pub fn validate_entity_yaml(style: EntityStyle, yaml: &str) -> EntityStyleValidation {
    let parsed: Result<serde_yaml::Value, _> = serde_yaml::from_str(yaml);
    let Ok(serde_yaml::Value::Mapping(map)) = parsed else {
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
