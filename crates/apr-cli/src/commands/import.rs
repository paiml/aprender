//! Import command implementation
//!
//! Implements APR-SPEC §13: Import/Convert Pipeline
//!
//! Downloads models from HuggingFace, converts to APR format with inline validation.

use crate::error::{CliError, Result};
use crate::output;
use aprender::format::{apr_import, Architecture, ImportOptions, Source, ValidationConfig};
use colored::Colorize;
use std::path::{Path, PathBuf};

/// Run the import command
#[provable_contracts_macros::contract("apr-cli-safety-v1", equation = "offline_guard")]
#[provable_contracts_macros::contract(
    "apr-cli-operations-v1",
    equation = "mutating_output_contract"
)]
pub(crate) fn run(
    source: &str,
    output: Option<&Path>,
    arch: Option<&str>,
    quantize: Option<&str>,
    strict: bool,
    preserve_q4k: bool,
    tokenizer: Option<&PathBuf>,
    enforce_provenance: bool,
    allow_no_config: bool,
    json: bool,
) -> Result<()> {
    contract_pre_format_conversion_roundtrip!();
    contract_pre_import_format_detection!();
    contract_pre_import_integrity!();
    // GH-267: Detect PyTorch model.bin format and give helpful error
    reject_pytorch_format(source)?;

    check_provenance(source, enforce_provenance)?;

    // GH-169: Derive output path from source if not provided
    let output_path = match output {
        Some(p) => p.to_path_buf(),
        None => derive_output_path(source)?,
    };
    let output = output_path.as_path();

    // GH-582: --preserve-q4k is now the default for GGUF imports
    if preserve_q4k {
        eprintln!(
            "  {} --preserve-q4k is now the default for GGUF imports (PMAT-103). Flag has no additional effect.",
            output::badge_warn("NOTE")
        );
    }

    // PMAT-103: If preserve_q4k is set and source is a local GGUF file,
    // use realizar's Q4K converter to preserve quantization
    #[cfg(feature = "inference")]
    if preserve_q4k {
        let source_path = std::path::Path::new(source);
        if source_path.exists()
            && source_path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            return run_q4k_import(source_path, output, json);
        }
    }

    // BUG-IMPORT-001 FIX: Warn if preserve_q4k is used but feature not enabled
    #[cfg(not(feature = "inference"))]
    if preserve_q4k {
        eprintln!(
            "  {} --preserve-q4k requires the 'inference' feature. \
             Falling back to standard import (Q4K will be dequantized to F32).",
            output::badge_warn("WARN")
        );
    }

    // Parse and display source info
    let parsed_source = Source::parse(source)
        .map_err(|e| CliError::ValidationFailed(format!("Invalid source: {e}")))?;

    let source_desc = describe_source(&parsed_source);

    // `--json` promises a machine-readable stdout: the banner and the aligned
    // key/value tables are human decoration and must not precede the document.
    if !json {
        output::header("APR Import Pipeline");
        println!(
            "{}",
            output::kv_table(&[
                ("Source", source_desc.clone()),
                ("Output", output.display().to_string()),
            ])
        );
        println!();
    }

    // Build import options
    let architecture = parse_architecture(arch)?;
    let options = ImportOptions {
        architecture,
        validation: if strict {
            ValidationConfig::Strict
        } else {
            ValidationConfig::Basic
        },
        quantize: parse_quantize(quantize)?,
        compress: None,
        strict,
        cache: true,
        tokenizer_path: tokenizer.cloned(),
        allow_no_config,
    };

    if !json {
        print_import_config(&options);
        output::pipeline_stage("Importing", output::StageStatus::Running);
    }
    let describe = ImportDescription {
        source: source_desc,
        output: output.display().to_string(),
        architecture: format!("{:?}", options.architecture),
        validation: format!("{:?}", options.validation),
        quantize: options.quantize.as_ref().map(|q| format!("{q:?}")),
    };

    // Run import pipeline
    let result = print_import_result(apr_import(source, output, options), &describe, json);
    contract_post_format_conversion_roundtrip!(&());
    contract_post_import_format_detection!(&());
    contract_post_import_integrity!(&());
    result
}

/// F-GT-001: Enforce provenance chain — reject pre-baked GGUF imports.
fn check_provenance(source: &str, enforce: bool) -> Result<()> {
    if !enforce {
        return Ok(());
    }
    let is_gguf = source.to_ascii_lowercase().ends_with(".gguf")
        || source.contains("-GGUF")
        || source.contains("-gguf");
    if is_gguf {
        return Err(CliError::ValidationFailed(
            "F-GT-001: --enforce-provenance rejects GGUF imports. \
             Use SafeTensors as the canonical source format for single-provenance testing. \
             See Section 0 of qwen2.5-coder-showcase-demo.md for rationale."
                .to_string(),
        ));
    }
    Ok(())
}

/// Describe a parsed source for display.
fn describe_source(source: &Source) -> String {
    match source {
        Source::HuggingFace { org, repo, file } => {
            let base = format!("hf://{org}/{repo}");
            file.as_ref()
                .map_or(base.clone(), |f| format!("{base}/{f}"))
        }
        Source::Local(path) => path.display().to_string(),
        Source::Url(url) => url.clone(),
    }
}

/// Parse architecture string into Architecture enum.
fn parse_architecture(arch: Option<&str>) -> Result<Architecture> {
    match arch {
        Some("whisper") => Ok(Architecture::Whisper),
        Some("llama") => Ok(Architecture::Llama),
        Some("bert") => Ok(Architecture::Bert),
        Some("qwen2") => Ok(Architecture::Qwen2),
        Some("qwen3") => Ok(Architecture::Qwen3),
        Some("qwen3_5" | "qwen3.5") => Ok(Architecture::Qwen3_5),
        Some("gpt2" | "starcoder" | "bigcode") => Ok(Architecture::Gpt2),
        Some("gpt-neox" | "gpt_neox" | "pythia") => Ok(Architecture::GptNeoX),
        Some("opt" | "galactica") => Ok(Architecture::Opt),
        Some("phi" | "phi3" | "phi4") => Ok(Architecture::Phi),
        Some("gemma" | "gemma2" | "gemma3") => Ok(Architecture::Gemma),
        Some("gemma-embedding2") => Ok(Architecture::EmbeddingGemma2),
        Some(unsupported @ ("falcon" | "mamba" | "t5")) => Err(CliError::ValidationFailed(format!(
            "Architecture '{unsupported}' is not yet supported. Tracking: https://github.com/anthropics/aprender/issues"
        ))),
        Some("auto") | None => Ok(Architecture::Auto),
        Some(other) => Err(CliError::ValidationFailed(format!(
            "Unknown architecture: {other}. Supported: whisper, llama, bert, qwen2, qwen3, qwen3_5, gpt2, starcoder, gpt-neox, opt, phi, gemma, gemma-embedding2, falcon, mamba, t5, auto"
        ))),
    }
}

/// Print import configuration.
fn print_import_config(options: &ImportOptions) {
    let mut config_pairs: Vec<(&str, String)> = vec![
        ("Architecture", format!("{:?}", options.architecture)),
        ("Validation", format!("{:?}", options.validation)),
    ];
    if let Some(q) = &options.quantize {
        config_pairs.push(("Quantization", format!("{q:?}")));
    }
    println!("{}", output::kv_table(&config_pairs));
    println!();
}

/// What the import resolved before running, so the `--json` document can echo
/// the same facts the human key/value tables show.
pub(crate) struct ImportDescription {
    pub(crate) source: String,
    pub(crate) output: String,
    pub(crate) architecture: String,
    pub(crate) validation: String,
    pub(crate) quantize: Option<String>,
}

/// The complete stdout of a successful `apr import --json`.
///
/// Rendering is kept separate from the pipeline so a unit test can assert the
/// exact string a consumer parses.
/// `score` is `None` when no QA check ran — `null`, never `0`. A zero score
/// and an unmeasured score are different facts, and printing the first for the
/// second is the #1866 defect in miniature.
pub(crate) fn import_json_stdout(
    describe: &ImportDescription,
    score: Option<u8>,
    grade: &str,
    passed: bool,
) -> String {
    import_json_stdout_with_warnings(describe, score, grade, passed, &[])
}

// serde_json::json!() uses infallible unwrap internally
#[allow(clippy::disallowed_methods)]
fn import_json_stdout_with_warnings(
    describe: &ImportDescription,
    score: Option<u8>,
    grade: &str,
    passed: bool,
    warnings: &[String],
) -> String {
    let doc = serde_json::json!({
        "source": describe.source,
        "output": describe.output,
        "architecture": describe.architecture,
        "validation": describe.validation,
        "quantize": describe.quantize,
        "score": score,
        "grade": grade,
        "status": if passed { "ok" } else { "warnings" },
        "warnings": warnings,
    });
    serde_json::to_string_pretty(&doc).unwrap_or_default()
}

/// Format `apr import --json` stdout from a [`ValidationReport`], including actionable warnings.
pub(crate) fn import_json_report(
    describe: &ImportDescription,
    report: &aprender::format::ValidationReport,
) -> String {
    let score = report.implemented_score();
    let pct = score.pct().map(|p| p.round() as u8);
    let passed = report.passed(95);
    let warnings = if passed {
        Vec::new()
    } else {
        format_import_warnings(report)
    };
    import_json_stdout_with_warnings(describe, pct, report.grade(), passed, &warnings)
}

/// Expected value and next step for the checks `apr import` can run.
///
/// Keyed by the check id the `AprValidator` assigns. Any other id returns
/// `None` and keeps the generic advice.
fn check_guidance(id: u8) -> Option<(&'static str, &'static str)> {
    match id {
        26 => Some((
            "0 NaN values",
            "NaN in the weights; re-download the source or re-convert it",
        )),
        27 => Some((
            "0 Inf values",
            "Inf in the weights; re-download the source or re-convert it",
        )),
        28 => Some((
            "LayerNorm weight mean in [0.5, 3.0]",
            "norm weights out of range; check the source dtype and conversion",
        )),
        31 => Some((
            "no tensor entirely zero",
            "a tensor is all zeros; check the source file was written completely",
        )),
        _ => None,
    }
}

/// One warning line for a check that failed or warned. Names the check id,
/// the observed value (`reason`), the expected value and the next step.
fn describe_check_problem(id: u8, name: &str, reason: &str, generic: &str) -> String {
    match check_guidance(id) {
        Some((expected, action)) => {
            format!("Check #{id} ({name}): {reason} — expected {expected}; {action}")
        }
        None => format!("Check #{id} ({name}): {reason} — {generic}"),
    }
}

/// Actionable per-check warnings/failures for `apr import` when `!report.passed(95)`.
pub(crate) fn format_import_warnings(report: &aprender::format::ValidationReport) -> Vec<String> {
    use aprender::format::CheckStatus::{Fail, Pass, Skip, Warn};
    let mut lines: Vec<String> = report
        .checks
        .iter()
        .filter_map(|c| match &c.status {
            Fail(r) => Some(describe_check_problem(
                c.id,
                c.name,
                r,
                "inspect source weights or re-run with --strict",
            )),
            Warn(r) => Some(describe_check_problem(c.id, c.name, r, "review the source")),
            Pass | Skip(_) => None,
        })
        .collect();
    // Only when NOTHING ran: a Pass or Warn/Fail alongside Skip stubs means checks ran.
    let executed = report
        .checks
        .iter()
        .filter(|c| !matches!(c.status, Skip(_)))
        .count();
    if lines.is_empty() && executed == 0 && !report.passed(95) {
        let s = report.implemented_score();
        lines.push(format!(
            concat!(
                "No implemented checks ran ({} of {} not implemented) — ",
                "run `apr validate` to verify output"
            ),
            s.not_implemented(),
            s.declared
        ));
    }
    lines
}

/// Print import result with validation report.
fn print_import_result(
    result: std::result::Result<aprender::format::ValidationReport, aprender::error::AprenderError>,
    describe: &ImportDescription,
    json: bool,
) -> Result<()> {
    match result {
        Ok(report) => {
            let grade = report.grade();
            // #1866: `passed`/`score` are measured against the checks that RAN.
            // They used to be measured against a fixed 100-point denominator
            // that the checklist can never reach — 22 of its 26 checks are
            // `Skip("Not implemented")` stubs — so `passed(95)` was
            // unreachable and EVERY successful import printed
            // "Import completed with warnings" next to Grade F.
            let score = report.implemented_score();
            let passed = report.passed(95);

            if json {
                // Exactly one JSON document on stdout, nothing else.
                println!("{}", import_json_report(describe, &report));
                return Ok(());
            }

            println!();
            output::subheader("Validation Report");
            println!(
                "{}",
                output::kv_table(&[
                    ("Score", format!("{score}")),
                    ("Grade", output::grade_color(grade).to_string()),
                ])
            );
            println!();

            if passed {
                println!("  {}", output::badge_pass("Import successful"));
            } else {
                println!("  {}", output::badge_warn("Import completed with warnings"));
                for line in format_import_warnings(&report) {
                    println!("    - {line}");
                }
            }

            Ok(())
        }
        Err(e) => {
            // Under `--json` the diagnostic travels on stderr and the exit code
            // carries the outcome, so a consumer parsing stdout sees a whole
            // document or nothing at all — never a half-written one.
            if !json {
                println!();
                println!("  {}", output::badge_fail("Import failed"));
            }
            Err(CliError::ValidationFailed(e.to_string()))
        }
    }
}

fn parse_quantize(
    quantize: Option<&str>,
) -> Result<Option<aprender::format::converter::QuantizationType>> {
    use aprender::format::converter::QuantizationType;

    match quantize {
        None => Ok(None),
        Some("int8") => Ok(Some(QuantizationType::Int8)),
        Some("int4") => Ok(Some(QuantizationType::Int4)),
        Some("fp16") => Ok(Some(QuantizationType::Fp16)),
        Some("q4k" | "q4_k") => Ok(Some(QuantizationType::Q4K)),
        Some(other) => Err(CliError::ValidationFailed(format!(
            "Unknown quantization: {other}. Supported: int8, int4, fp16, q4k"
        ))),
    }
}

/// The complete stdout of a successful `apr import --preserve-q4k --json`.
// serde_json::json!() uses infallible unwrap internally
#[cfg(feature = "inference")]
#[allow(clippy::disallowed_methods)]
pub(crate) fn q4k_import_json_stdout(
    source: &str,
    output: &str,
    stats: &realizar::convert::Q4KConversionStats,
) -> String {
    let doc = serde_json::json!({
        "source": source,
        "output": output,
        "mode": "q4k",
        "tensor_count": stats.tensor_count,
        "q4k_tensor_count": stats.q4k_tensor_count,
        "total_bytes": stats.total_bytes,
        "architecture": stats.architecture,
        "num_layers": stats.num_layers,
        "hidden_size": stats.hidden_size,
        "status": "ok",
    });
    serde_json::to_string_pretty(&doc).unwrap_or_default()
}

/// PMAT-103: Import GGUF file to APR with Q4K quantization preserved
///
/// This uses realizar's `GgufToAprQ4KConverter` to create an APR file
/// that preserves raw Q4K bytes for fused kernel inference.
#[cfg(feature = "inference")]
fn run_q4k_import(source: &Path, output: &Path, json: bool) -> Result<()> {
    use humansize::{format_size, BINARY};
    use realizar::convert::GgufToAprQ4KConverter;

    if !json {
        output::header("APR Q4K Import (Fused Kernel)");
        println!(
            "{}",
            output::kv_table(&[
                ("Source", format!("{} (GGUF)", source.display())),
                ("Output", format!("{} (APR with Q4K)", output.display())),
            ])
        );
        println!();
        output::pipeline_stage("Preserving Q4K quantization", output::StageStatus::Running);
    }

    // Use realizar's Q4K converter
    match GgufToAprQ4KConverter::convert(source, output) {
        Ok(stats) => {
            if json {
                println!(
                    "{}",
                    q4k_import_json_stdout(
                        &source.display().to_string(),
                        &output.display().to_string(),
                        &stats,
                    )
                );
                return Ok(());
            }
            println!();
            output::subheader("Q4K Import Report");
            println!(
                "{}",
                output::kv_table(&[
                    ("Total tensors", stats.tensor_count.to_string()),
                    ("Q4K tensors", stats.q4k_tensor_count.to_string()),
                    ("Total bytes", format_size(stats.total_bytes as u64, BINARY)),
                    ("Architecture", stats.architecture.clone()),
                    ("Layers", stats.num_layers.to_string()),
                    ("Hidden size", stats.hidden_size.to_string()),
                ])
            );
            println!();
            println!("  {}", output::badge_pass("Q4K import successful"));
            println!(
                "{}",
                "  Model ready for fused kernel inference (30+ tok/s CPU target)".dimmed()
            );
            Ok(())
        }
        Err(e) => {
            if !json {
                println!();
                println!("  {}", output::badge_fail("Q4K import failed"));
            }
            Err(CliError::ValidationFailed(e.to_string()))
        }
    }
}

/// Derive output .apr filename from source (GH-169)
///
/// Examples:
/// - hf://Qwen/Qwen2.5-Coder-1.5B-Instruct → Qwen2.5-Coder-1.5B-Instruct.apr
/// - hf://Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/model.gguf → model.apr
/// - /path/to/model.gguf → model.apr
/// - /path/to/model.safetensors → model.apr
fn derive_output_path(source: &str) -> Result<PathBuf> {
    // Parse the source to extract a reasonable filename
    if let Ok(parsed) = Source::parse(source) {
        match parsed {
            Source::HuggingFace { org: _, repo, file } => {
                // If file is specified, use its stem; otherwise use repo name
                let base_name = if let Some(f) = file {
                    Path::new(&f)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&repo)
                        .to_string()
                } else {
                    repo
                };
                Ok(PathBuf::from(format!("{base_name}.apr")))
            }
            Source::Local(path) => {
                let stem = path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| {
                    CliError::ValidationFailed("Cannot derive output name from source".into())
                })?;
                Ok(PathBuf::from(format!("{stem}.apr")))
            }
            Source::Url(url) => {
                // Extract filename from URL string
                let filename = url.rsplit('/').next().unwrap_or("model");
                let stem = Path::new(filename)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model");
                Ok(PathBuf::from(format!("{stem}.apr")))
            }
        }
    } else {
        // Fallback: try to extract filename from source string
        let path = Path::new(source);
        let stem = path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| {
            CliError::ValidationFailed(
                "Cannot derive output name from source. Please specify --output.".into(),
            )
        })?;
        Ok(PathBuf::from(format!("{stem}.apr")))
    }
}

/// GH-267: Detect PyTorch model.bin files and give actionable conversion advice.
///
/// PyTorch checkpoints use Python pickle (magic: 0x80 0x02..0x05) or ZIP
/// (magic: PK\x03\x04). Neither can be parsed safely in pure Rust.
fn reject_pytorch_format(source: &str) -> Result<()> {
    let path = Path::new(source);

    // Check extension first (.bin is the standard PyTorch extension)
    let is_bin_extension = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bin") || ext.eq_ignore_ascii_case("pt"));
    if !is_bin_extension {
        return Ok(());
    }

    // Verify by reading magic bytes if the file exists locally
    if path.exists() {
        if let Ok(magic) = read_magic_bytes(path) {
            if is_pytorch_magic(&magic) {
                return Err(pytorch_conversion_error(source));
            }
        }
        // .bin file exists but isn't PyTorch — could be other binary, let pipeline handle it
        return Ok(());
    }

    // Remote .bin file — reject based on extension alone
    Err(pytorch_conversion_error(source))
}

fn read_magic_bytes(path: &Path) -> std::io::Result<[u8; 4]> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = [0u8; 4];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Check if magic bytes indicate PyTorch format (pickle or ZIP).
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_pytorch_magic(magic: &[u8; 4]) -> bool {
    // ZIP archive (torch.save with _use_new_zipfile_serialization=True, default since PyTorch 1.6)
    if magic[0..4] == *b"PK\x03\x04" {
        return true;
    }
    // Python pickle protocol (older torch.save)
    if magic[0] == 0x80 && (2..=5).contains(&magic[1]) {
        return true;
    }
    false
}

fn pytorch_conversion_error(source: &str) -> CliError {
    CliError::ValidationFailed(format!(
        "GH-267: '{source}' appears to be a PyTorch checkpoint (model.bin / .pt).\n\
         \n\
         PyTorch checkpoints use Python pickle format which cannot be parsed in pure Rust.\n\
         Convert to SafeTensors first using one of these methods:\n\
         \n\
         Method 1 (recommended): HuggingFace CLI\n\
           pip install huggingface-hub\n\
           huggingface-cli convert {source} --to safetensors\n\
         \n\
         Method 2: Python one-liner\n\
           pip install torch safetensors\n\
           python -c \"import torch; from safetensors.torch import save_file; \\\n\
             sd = torch.load('{source}', weights_only=True); \\\n\
             save_file(sd, '{source}'.replace('.bin', '.safetensors'))\"\n\
         \n\
         Then import the resulting .safetensors file:\n\
           apr import model.safetensors -o model.apr"
    ))
}

#[cfg(test)]
#[path = "import_tests.rs"]
mod tests;
