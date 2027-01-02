//! Verified dense fine-tuning presets and presence-aware deterministic VRAM solver.
//!
//! Hardware-independent by default: `--plan` / `--dry-run` never probe live GPU VRAM;
//! callers either rely on the preset's declared VRAM target or supply an explicit
//! `--vram <GB>` budget. Explicit overrides are merged as constraints BEFORE solving
//! and revalidated afterwards so OOM or contradictory combinations fail closed.

use crate::error::{CliError, Result};
use serde::{Deserialize, Serialize};

/// Architecture family supported by the v1 dense preset capability matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PresetArchFamily {
    /// Dense causal decoder-only Transformer (Qwen2.5, Qwen3, Llama 3.1).
    DenseCausalLm,
}

/// Provenance of a resolved field in [`ResolvedPresetPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum FieldSource {
    /// Filled from the named preset's verified default.
    Preset,
    /// Computed deterministically by the VRAM/capacity solver.
    Solver,
    /// Supplied explicitly by the caller (recipe YAML or CLI flag).
    Explicit,
}

/// Static verified specification for one built-in fine-tuning preset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PresetSpec {
    /// Canonical preset identifier (e.g. `qwen2.5-coder-7b`).
    pub(crate) name: &'static str,
    /// Verified architecture family.
    pub(crate) arch_family: PresetArchFamily,
    /// Human-readable model size string passed to `finetune::plan`.
    pub(crate) model_size: &'static str,
    /// Nominal parameter count (billions).
    pub(crate) params_b: f64,
    /// Conservative minimum VRAM (GiB) required for the default method.
    pub(crate) min_vram_gb: f64,
    /// Default target VRAM (GiB) when caller omits `--vram`.
    pub(crate) default_vram_gb: f64,
    /// Default method (`"lora"` or `"qlora"`).
    pub(crate) default_method: &'static str,
    /// Default LoRA rank.
    pub(crate) default_rank: u32,
    /// Default LoRA alpha.
    pub(crate) default_alpha: f64,
    /// Default learning rate.
    pub(crate) default_lr: f64,
    /// Default maximum sequence length.
    pub(crate) default_max_seq_len: usize,
    /// Default training epochs.
    pub(crate) default_epochs: u32,
    /// Backends verified for this preset.
    pub(crate) supported_backends: &'static [&'static str],
}

/// Built-in v1 verified dense decoder presets.
pub(crate) const VERIFIED_PRESETS: &[PresetSpec] = &[
    PresetSpec {
        name: "qwen3-1.5b",
        arch_family: PresetArchFamily::DenseCausalLm,
        model_size: "1.5B",
        params_b: 1.5,
        min_vram_gb: 6.0,
        default_vram_gb: 16.0,
        default_method: "lora",
        default_rank: 16,
        default_alpha: 32.0,
        default_lr: 2e-4,
        default_max_seq_len: 2048,
        default_epochs: 3,
        supported_backends: &["auto", "cuda", "wgpu"],
    },
    PresetSpec {
        name: "qwen2.5-coder-7b",
        arch_family: PresetArchFamily::DenseCausalLm,
        model_size: "7B",
        params_b: 7.0,
        min_vram_gb: 12.0,
        default_vram_gb: 24.0,
        default_method: "qlora",
        default_rank: 32,
        default_alpha: 64.0,
        default_lr: 1.5e-4,
        default_max_seq_len: 2048,
        default_epochs: 3,
        supported_backends: &["auto", "cuda", "wgpu"],
    },
    PresetSpec {
        name: "qwen3-7b",
        arch_family: PresetArchFamily::DenseCausalLm,
        model_size: "7B",
        params_b: 7.0,
        min_vram_gb: 12.0,
        default_vram_gb: 24.0,
        default_method: "qlora",
        default_rank: 32,
        default_alpha: 64.0,
        default_lr: 1.5e-4,
        default_max_seq_len: 2048,
        default_epochs: 3,
        supported_backends: &["auto", "cuda", "wgpu"],
    },
    PresetSpec {
        name: "llama3.1-8b",
        arch_family: PresetArchFamily::DenseCausalLm,
        model_size: "8B",
        params_b: 8.0,
        min_vram_gb: 14.0,
        default_vram_gb: 24.0,
        default_method: "qlora",
        default_rank: 32,
        default_alpha: 64.0,
        default_lr: 1.5e-4,
        default_max_seq_len: 2048,
        default_epochs: 3,
        supported_backends: &["auto", "cuda", "wgpu"],
    },
];

/// Comma-separated list of all valid preset names (for deterministic error messages).
#[must_use]
pub(crate) fn valid_preset_names() -> String {
    VERIFIED_PRESETS
        .iter()
        .map(|p| p.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Look up a verified preset by exact canonical name.
pub(crate) fn lookup_preset(name: &str) -> Result<&'static PresetSpec> {
    let trimmed = name.trim();
    VERIFIED_PRESETS
        .iter()
        .find(|p| p.name == trimmed)
        .ok_or_else(|| {
            CliError::ValidationFailed(format!(
                "unknown preset '{trimmed}'; valid presets: {}",
                valid_preset_names()
            ))
        })
}

/// Presence-aware caller overrides applied over a preset before constraint revalidation.
#[derive(Debug, Clone, Default)]
pub(crate) struct PresetOverrides {
    pub(crate) method: Option<String>,
    pub(crate) vram_gb: Option<f64>,
    pub(crate) rank: Option<u32>,
    pub(crate) lora_alpha: Option<f64>,
    pub(crate) learning_rate: Option<f64>,
    pub(crate) max_seq_len: Option<usize>,
    pub(crate) epochs: Option<u32>,
    pub(crate) model_size: Option<String>,
    pub(crate) gpu_backend: Option<String>,
    pub(crate) quantize_nf4: Option<bool>,
}

/// Per-field provenance map for a resolved preset plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PresetProvenance {
    pub(crate) method: FieldSource,
    pub(crate) vram_gb: FieldSource,
    pub(crate) rank: FieldSource,
    pub(crate) lora_alpha: FieldSource,
    pub(crate) learning_rate: FieldSource,
    pub(crate) max_seq_len: FieldSource,
    pub(crate) epochs: FieldSource,
    pub(crate) model_size: FieldSource,
}

/// Deterministic, revalidated plan produced by [`resolve_preset_plan`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ResolvedPresetPlan {
    pub(crate) preset: &'static str,
    pub(crate) arch_family: PresetArchFamily,
    pub(crate) method: String,
    pub(crate) vram_gb: f64,
    pub(crate) estimated_vram_gb: f64,
    pub(crate) rank: u32,
    pub(crate) lora_alpha: f64,
    pub(crate) learning_rate: f64,
    pub(crate) max_seq_len: usize,
    pub(crate) epochs: u32,
    pub(crate) model_size: String,
    pub(crate) quantize_nf4: bool,
    pub(crate) provenance: PresetProvenance,
}

/// Conservative deterministic VRAM estimate (GiB) for dense causal LoRA/QLoRA.
fn estimate_dense_vram_gb(params_b: f64, method: &str, rank: u32, max_seq_len: usize) -> f64 {
    let weight_bytes_per_param = if method == "qlora" { 0.55 } else { 2.0 };
    let weights_gb = params_b * weight_bytes_per_param;
    let adapter_gb = (f64::from(rank) / 32.0) * (params_b * 0.08);
    let activation_gb = (max_seq_len as f64 / 2048.0) * (params_b * 0.45);
    let overhead_gb = 1.5;
    weights_gb + adapter_gb + activation_gb + overhead_gb
}

fn check_pos_f64(flag: &str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        return Ok(());
    }
    Err(CliError::ValidationFailed(format!(
        "invalid {flag}: {value} (must be finite and > 0)"
    )))
}

fn check_pos_u64(flag: &str, value: u64) -> Result<()> {
    if value > 0 {
        return Ok(());
    }
    Err(CliError::ValidationFailed(format!(
        "invalid {flag}: 0 (must be > 0)"
    )))
}

fn pick_or_preset<T>(override_val: Option<T>, default_val: T) -> (T, FieldSource) {
    match override_val {
        Some(v) => (v, FieldSource::Explicit),
        None => (default_val, FieldSource::Preset),
    }
}

fn resolve_method(
    spec: &PresetSpec,
    override_method: Option<&str>,
) -> Result<(String, FieldSource)> {
    match override_method {
        Some(m) if !m.eq_ignore_ascii_case("auto") => {
            let norm = m.to_ascii_lowercase();
            if !matches!(norm.as_str(), "lora" | "qlora") {
                return Err(CliError::ValidationFailed(format!(
                    "preset '{}' supports method lora or qlora, got '{m}'",
                    spec.name
                )));
            }
            Ok((norm, FieldSource::Explicit))
        }
        _ => Ok((spec.default_method.to_string(), FieldSource::Preset)),
    }
}

fn resolve_alpha(spec: &PresetSpec, overrides: &PresetOverrides, rank: u32) -> (f64, FieldSource) {
    match overrides.lora_alpha {
        Some(a) => (a, FieldSource::Explicit),
        None if overrides.rank.is_some() => (f64::from(rank) * 2.0, FieldSource::Solver),
        None => (spec.default_alpha, FieldSource::Preset),
    }
}

/// Resolve a named preset with presence-aware overrides and fail-closed constraint revalidation.
pub(crate) fn resolve_preset_plan(
    preset_name: &str,
    overrides: &PresetOverrides,
) -> Result<ResolvedPresetPlan> {
    let spec = lookup_preset(preset_name)?;

    if let Some(backend) = overrides.gpu_backend.as_deref() {
        if !spec.supported_backends.contains(&backend) {
            return Err(CliError::ValidationFailed(format!(
                "preset '{}' does not support --gpu-backend '{}'; supported: {}",
                spec.name,
                backend,
                spec.supported_backends.join(", ")
            )));
        }
    }

    let (method, method_src) = resolve_method(spec, overrides.method.as_deref())?;
    let (vram_gb, vram_src) = pick_or_preset(overrides.vram_gb, spec.default_vram_gb);
    let (rank, rank_src) = pick_or_preset(overrides.rank, spec.default_rank);
    let (lora_alpha, alpha_src) = resolve_alpha(spec, overrides, rank);
    let (learning_rate, lr_src) = pick_or_preset(overrides.learning_rate, spec.default_lr);
    let (max_seq_len, seq_src) = pick_or_preset(overrides.max_seq_len, spec.default_max_seq_len);
    let (epochs, epochs_src) = pick_or_preset(overrides.epochs, spec.default_epochs);
    let custom_size = overrides
        .model_size
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let (model_size, size_src) = pick_or_preset(custom_size, spec.model_size.to_string());

    check_pos_f64("--vram", vram_gb)?;
    if vram_gb < spec.min_vram_gb {
        return Err(CliError::ValidationFailed(format!(
            "preset '{}' requires at least {:.1} GiB VRAM (min_vram_gb), got {:.1} GiB",
            spec.name, spec.min_vram_gb, vram_gb
        )));
    }
    check_pos_u64("--rank", u64::from(rank))?;
    check_pos_f64("--lora-alpha", lora_alpha)?;
    check_pos_f64("--learning-rate", learning_rate)?;
    check_pos_u64("--max-seq-len", max_seq_len as u64)?;
    check_pos_u64("--epochs", u64::from(epochs))?;

    let estimated_vram_gb = estimate_dense_vram_gb(spec.params_b, &method, rank, max_seq_len);
    if estimated_vram_gb > vram_gb {
        return Err(CliError::ValidationFailed(format!(
            "preset '{}' ({method}, rank={rank}, max_seq_len={max_seq_len}) estimates \
             {estimated_vram_gb:.1} GiB VRAM, exceeding budget {vram_gb:.1} GiB \
             (lower --max-seq-len/--rank, use --method qlora, or raise --vram)",
            spec.name
        )));
    }

    let quantize_nf4 = overrides.quantize_nf4.unwrap_or_else(|| method == "qlora");

    Ok(ResolvedPresetPlan {
        preset: spec.name,
        arch_family: spec.arch_family,
        method,
        vram_gb,
        estimated_vram_gb,
        rank,
        lora_alpha,
        learning_rate,
        max_seq_len,
        epochs,
        model_size,
        quantize_nf4,
        provenance: PresetProvenance {
            method: method_src,
            vram_gb: vram_src,
            rank: rank_src,
            lora_alpha: alpha_src,
            learning_rate: lr_src,
            max_seq_len: seq_src,
            epochs: epochs_src,
            model_size: size_src,
        },
    })
}

#[cfg(test)]
#[path = "finetune_preset_tests.rs"]
mod tests;
