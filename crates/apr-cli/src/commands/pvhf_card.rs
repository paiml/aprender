//! PVHF-001 H6: Deterministic `model_card.nt`, `README.md`, and POSIX `repro.sh`
//! generator for `APR-PUBLISH-001` (#10101).

use super::pvhf_parity::ParityVerdict;
use crate::error::CliError;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const HF_NS: &str = "https://ont.paiml.dev/v1alpha1/hf/";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const XSD_STRING: &str = "http://www.w3.org/2001/XMLSchema#string";
const XSD_DOUBLE: &str = "http://www.w3.org/2001/XMLSchema#double";
const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";
const XSD_BOOLEAN: &str = "http://www.w3.org/2001/XMLSchema#boolean";

/// Metadata and verification evidence bundled into a sovereign HF release.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCardSpec {
    /// Target HuggingFace repo (`org/repo`).
    pub repo_id: String,
    /// Human-readable model name.
    pub model_name: String,
    /// Base model identifier.
    pub base_model: String,
    /// SPDX license identifier (e.g. `apache-2.0`).
    pub license: String,
    /// Relative `.apr` filename in the release directory.
    pub apr_filename: String,
    /// Lowercase hex SHA-256 of the `.apr` artifact.
    pub apr_sha256: String,
    /// Lowercase hex SHA-256 of the reference Safetensors artifact.
    pub safetensors_sha256: String,
    /// Parity gate verdict.
    pub parity: ParityVerdict,
    /// Held-out evaluation dataset name.
    pub eval_dataset: String,
    /// Held-out evaluation score.
    pub eval_score: f64,
    /// Pinned verification command invoked by `repro.sh`.
    pub verify_command: String,
}

/// Paths written by [`write_publish_bundle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishBundlePaths {
    /// Deterministic N-Triples model card (`model_card.nt`).
    pub model_card_nt: PathBuf,
    /// HuggingFace `README.md` with YAML front-matter.
    pub readme_md: PathBuf,
    /// Strict POSIX `repro.sh` verification script.
    pub repro_sh: PathBuf,
}

fn nt_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn triple_iri(subj: &str, pred: &str, obj: &str) -> String {
    format!("<{subj}> <{pred}> <{obj}> .")
}

fn triple_lit(subj: &str, pred: &str, val: &str, dt: &str) -> String {
    format!("<{subj}> <{pred}> \"{}\"^^<{dt}> .", nt_escape(val))
}

/// Render byte-deterministic, lexicographically sorted N-Triples (`model_card.nt`).
#[must_use]
pub fn render_model_card_nt(spec: &ModelCardSpec) -> String {
    let subj = format!("urn:paiml:hf:model:{}", spec.repo_id);
    let mut lines = vec![
        triple_iri(&subj, RDF_TYPE, &format!("{HF_NS}ModelCard")),
        triple_lit(&subj, &format!("{HF_NS}repoId"), &spec.repo_id, XSD_STRING),
        triple_lit(
            &subj,
            &format!("{HF_NS}modelName"),
            &spec.model_name,
            XSD_STRING,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}baseModel"),
            &spec.base_model,
            XSD_STRING,
        ),
        triple_lit(&subj, &format!("{HF_NS}license"), &spec.license, XSD_STRING),
        triple_lit(
            &subj,
            &format!("{HF_NS}aprSha256"),
            &spec.apr_sha256,
            XSD_STRING,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}safetensorsSha256"),
            &spec.safetensors_sha256,
            XSD_STRING,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}parityPassed"),
            if spec.parity.passed { "true" } else { "false" },
            XSD_BOOLEAN,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}parityMaxLogitDelta"),
            &format!("{:.6e}", spec.parity.max_logit_delta),
            XSD_DOUBLE,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}parityTop1Agreement"),
            &format!("{:.6}", spec.parity.top1_agreement),
            XSD_DOUBLE,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}paritySamples"),
            &spec.parity.samples_checked.to_string(),
            XSD_INTEGER,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}evalDataset"),
            &spec.eval_dataset,
            XSD_STRING,
        ),
        triple_lit(
            &subj,
            &format!("{HF_NS}evalScore"),
            &format!("{:.6}", spec.eval_score),
            XSD_DOUBLE,
        ),
    ];
    lines.sort();
    lines.dedup();
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// Render deterministic HuggingFace `README.md` with YAML front-matter.
#[must_use]
pub fn render_model_card_readme(spec: &ModelCardSpec) -> String {
    let status = if spec.parity.passed { "PASS" } else { "FAIL" };
    format!(
        "---\n\
license: {license}\n\
base_model: {base_model}\n\
tags:\n\
  - apr\n\
  - provable-contracts\n\
---\n\
\n\
# {model_name}\n\
\n\
- **Repository:** `{repo_id}`\n\
- **Artifact:** `{apr_file}` (`sha256:{apr_sha}`)\n\
- **Reference Safetensors:** `sha256:{st_sha}`\n\
- **Parity Gate:** `{status}` (max logit delta `{delta:.6e}`, top-1 `{top1:.2}%`, samples `{n}`)\n\
- **Held-Out Eval:** `{eval_ds}` = `{eval_score:.4}`\n\
- **Machine-Readable Card:** `model_card.nt`\n\
- **Reproduction Script:** `sh repro.sh`\n",
        license = spec.license,
        base_model = spec.base_model,
        model_name = spec.model_name,
        repo_id = spec.repo_id,
        apr_file = spec.apr_filename,
        apr_sha = spec.apr_sha256,
        st_sha = spec.safetensors_sha256,
        delta = spec.parity.max_logit_delta,
        top1 = spec.parity.top1_agreement * 100.0,
        n = spec.parity.samples_checked,
        eval_ds = spec.eval_dataset,
        eval_score = spec.eval_score,
    )
}

/// Render a strict POSIX `/bin/sh` reproduction script (`repro.sh`).
#[must_use]
pub fn render_repro_sh(spec: &ModelCardSpec) -> String {
    format!(
        "#!/bin/sh\n\
# Deterministic reproduction script for {repo_id} (PVHF-001 H6).\n\
set -eu\n\
\n\
EXPECTED_SHA=\"{sha}\"\n\
ARTIFACT=\"{artifact}\"\n\
\n\
if [ ! -f \"$ARTIFACT\" ]; then\n\
  printf 'FAIL: missing artifact %s\\n' \"$ARTIFACT\" >&2\n\
  exit 1\n\
fi\n\
\n\
ACTUAL_SHA=\"$(sha256sum \"$ARTIFACT\" | awk '{{print $1}}')\"\n\
if [ \"$ACTUAL_SHA\" != \"$EXPECTED_SHA\" ]; then\n\
  printf 'FAIL: sha256 mismatch for %s (got %s, expected %s)\\n' \"$ARTIFACT\" \"$ACTUAL_SHA\" \"$EXPECTED_SHA\" >&2\n\
  exit 1\n\
fi\n\
\n\
{cmd}\n",
        repo_id = spec.repo_id,
        sha = spec.apr_sha256,
        artifact = spec.apr_filename,
        cmd = spec.verify_command,
    )
}

/// Write `model_card.nt`, `README.md`, and `repro.sh` into `dir`.
pub fn write_publish_bundle(
    dir: &Path,
    spec: &ModelCardSpec,
) -> Result<PublishBundlePaths, CliError> {
    if !spec.parity.passed {
        return Err(CliError::ValidationFailed(format!(
            "cannot generate publish bundle: parity gate failed ({})",
            spec.parity.failures.join("; ")
        )));
    }
    let model_card_nt = dir.join("model_card.nt");
    let readme_md = dir.join("README.md");
    let repro_sh = dir.join("repro.sh");

    std::fs::write(&model_card_nt, render_model_card_nt(spec))?;
    std::fs::write(&readme_md, render_model_card_readme(spec))?;
    std::fs::write(&repro_sh, render_repro_sh(spec))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&repro_sh, std::fs::Permissions::from_mode(0o755))?;
    }

    Ok(PublishBundlePaths {
        model_card_nt,
        readme_md,
        repro_sh,
    })
}

#[cfg(test)]
#[path = "pvhf_card_tests.rs"]
mod tests;
