//! Quantize command implementation (GH-243)
//!
//! Unified quantization pipeline with support for multiple schemes
//! and output formats. Surfaces entrenar's quantization pipeline
//! through the apr CLI.
//!
//! # Example
//!
//! ```bash
//! apr quantize model.apr --scheme int4 -o model-int4.apr
//! apr quantize model.safetensors --scheme q4k --format gguf -o model.gguf
//! apr quantize model.apr --batch int4,int8,q4k -o models/
//! apr quantize model.apr --scheme int4 --plan --json
//! ```

use crate::error::{CliError, Result};
use crate::output;
use aprender::format::{
    apr_convert, q4k_output_size_estimate, streaming_quantize_peak_estimate, ConvertOptions,
    QuantizationType,
};
use humansize::{format_size, BINARY};
use std::path::Path;

/// Quantization scheme selection
#[derive(Debug, Clone, Copy)]
pub enum QuantScheme {
    Int8,
    Int4,
    Fp16,
    Q4K,
}

impl std::str::FromStr for QuantScheme {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "int8" | "i8" | "q8_0" => Ok(Self::Int8),
            "int4" | "i4" | "q4_0" => Ok(Self::Int4),
            "fp16" | "f16" | "half" => Ok(Self::Fp16),
            "q4k" | "q4_k" | "q4_k_m" => Ok(Self::Q4K),
            _ => Err(format!(
                "Unknown quantization scheme: {s}. Supported: int8, int4, fp16, q4k"
            )),
        }
    }
}

impl From<QuantScheme> for QuantizationType {
    fn from(s: QuantScheme) -> Self {
        match s {
            QuantScheme::Int8 => Self::Int8,
            QuantScheme::Int4 => Self::Int4,
            QuantScheme::Fp16 => Self::Fp16,
            QuantScheme::Q4K => Self::Q4K,
        }
    }
}

impl QuantScheme {
    const fn target_bpw(self) -> f64 {
        match self {
            Self::Int8 => 8.0,
            Self::Int4 => 4.0,
            Self::Fp16 => 16.0,
            Self::Q4K => 4.5,
        }
    }
}

/// Estimate memory requirements for quantization (F32 input assumption — non-Q4K only)
fn estimate_memory(file_size: u64, scheme: QuantScheme) -> (u64, u64, f64) {
    let bits_per_weight = scheme.target_bpw();
    let input_size = file_size;
    let output_size = (file_size as f64 * bits_per_weight / 32.0) as u64;
    let reduction = ratio(input_size, output_size);
    (input_size, output_size, reduction)
}

/// Reduction ratio input/output, guarding division by zero.
fn ratio(input_size: u64, output_size: u64) -> f64 {
    if output_size > 0 {
        input_size as f64 / output_size as f64
    } else {
        1.0
    }
}

/// Refuse an incomplete split GGUF shard (`*-NNNNN-of-MMMMM.gguf` missing siblings).
fn check_split_shard_complete(file: &Path) -> Result<()> {
    let Some(name) = file.file_name().and_then(|s| s.to_str()) else {
        return Ok(());
    };
    let Some(stem) = name.strip_suffix(".gguf") else {
        return Ok(());
    };
    let Some((prefix, of_part)) = stem.rsplit_once("-of-") else {
        return Ok(());
    };
    let Some((base, idx_str)) = prefix.rsplit_once('-') else {
        return Ok(());
    };
    let is_5d = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !is_5d(idx_str) || !is_5d(of_part) {
        return Ok(());
    }
    let (total, idx): (u32, u32) = (of_part.parse().unwrap_or(0), idx_str.parse().unwrap_or(0));
    if idx == 0 || total == 0 || idx > total || total > 1024 {
        return Err(CliError::ValidationFailed(format!(
            "Malformed split GGUF shard index {idx}-of-{total} in '{}' (#9098)",
            file.display()
        )));
    }
    if total < 2 {
        return Ok(());
    }
    let width = of_part.len();
    let parent = file.parent().unwrap_or_else(|| Path::new("."));
    for shard in 1..=total {
        let sibling = parent.join(format!("{base}-{shard:0width$}-of-{total:0width$}.gguf"));
        if !sibling.exists() {
            return Err(CliError::ValidationFailed(format!(
                "Incomplete split GGUF shard: missing sibling '{}' (refusing partial-shard plan, #9098)",
                sibling.display()
            )));
        }
    }
    Ok(())
}

/// Detect already-quantized input precision from standard GGUF quant tags.
fn inferred_input_bpw(file: &Path) -> Option<f64> {
    let upper = file.file_name()?.to_str()?.to_ascii_uppercase();
    for (tag, bpw) in [
        ("IQ1_S", 1.5625),
        ("IQ1_", 1.75),
        ("IQ2_XXS", 2.0625),
        ("IQ2_XS", 2.3125),
        ("IQ2_", 2.5625),
        ("Q2_K", 2.625),
        ("IQ3_XXS", 3.0625),
        ("IQ3_", 3.4375),
        ("Q3_K", 3.4375),
        ("IQ4_NL", 4.5),
        ("IQ4_", 4.25),
        ("Q4_0", 4.5),
        ("Q4_1", 5.0),
        ("Q4_K", 4.5),
        ("Q5_0", 5.5),
        ("Q5_1", 6.0),
        ("Q5_K", 5.5),
        ("Q6_K", 6.5625),
        ("Q8_0", 8.5),
    ] {
        if upper.contains(tag) {
            return Some(bpw);
        }
    }
    None
}

/// #2392 & #9098 (`quantize_plan_estimate_honesty`): fail-closed size estimate for `--plan`.
///
/// Refuses incomplete split shards, inputs already quantized to `<= target_bpw`,
/// and Q4K plans whose tensor index cannot be parsed (never silently falling back
/// to the flat F32 `4.5/32.0 = 7.11x` ratio).
fn estimate_sizes(file: &Path, file_size: u64, scheme: QuantScheme) -> Result<(u64, u64, f64)> {
    check_split_shard_complete(file)?;
    if let Some(in_bpw) = inferred_input_bpw(file) {
        if in_bpw <= scheme.target_bpw() {
            return Err(CliError::ValidationFailed(format!(
                "Input '{}' is already quantized (~{in_bpw:.1} bpw <= target {scheme:?} {:.1} bpw); refusing re-quantization plan (#9098)",
                file.display(),
                scheme.target_bpw()
            )));
        }
    }
    if matches!(scheme, QuantScheme::Q4K) {
        let payload = q4k_output_size_estimate(file).ok_or_else(|| {
            CliError::ValidationFailed(format!(
                "Cannot estimate Q4K output size for '{}': tensor index unreadable (refusing silent F32 fallback, #9098)",
                file.display()
            ))
        })?;
        return Ok((file_size, payload, ratio(file_size, payload)));
    }
    Ok(estimate_memory(file_size, scheme))
}

/// `--format` and the name of the output must name the same format (#6532).
fn check_output_format(format: Option<&str>, scheme: QuantScheme, output: &Path) -> Result<()> {
    let Some(asked) = format else {
        return Ok(());
    };
    let written = match output.extension().and_then(|e| e.to_str()) {
        Some(named @ ("apr" | "safetensors" | "gguf")) => named,
        _ if asked == "gguf" => "gguf",
        _ if matches!(scheme, QuantScheme::Q4K) => "apr",
        _ => "safetensors",
    };
    if asked == written {
        return Ok(());
    }
    Err(CliError::ValidationFailed(format!(
        "--format {asked} does not match '{}', which would be written in the {written} format. \
         Name the output .{asked}",
        output.display()
    )))
}

/// An unknown `--format`, or one that `--batch` would ignore, is refused.
fn check_format_name(format: Option<&str>, batch_writes: bool) -> Result<()> {
    match format {
        None => Ok(()),
        Some(_) if batch_writes => Err(CliError::ValidationFailed(
            "--format is not used with --batch: every output takes the input's extension"
                .to_string(),
        )),
        Some("apr" | "safetensors" | "gguf") => Ok(()),
        Some(other) => Err(CliError::ValidationFailed(format!(
            "Unknown output format: {other}. Use: apr, safetensors, gguf"
        ))),
    }
}

/// Run the quantize command
#[allow(clippy::too_many_arguments)]
#[allow(clippy::disallowed_methods)]
#[provable_contracts_macros::contract(
    "apr-cli-operations-v1",
    equation = "mutating_output_contract"
)]
pub(crate) fn run(
    file: &Path,
    scheme: &str,
    output_path: Option<&Path>,
    format: Option<&str>,
    batch: Option<&str>,
    plan_only: bool,
    force: bool,
    json_output: bool,
) -> Result<()> {
    contract_pre_quantize!();
    contract_pre_quantize_precision_bound!();
    if !file.exists() {
        return Err(CliError::FileNotFound(file.to_path_buf()));
    }

    let quant_scheme: QuantScheme = scheme.parse().map_err(CliError::ValidationFailed)?;
    check_format_name(format, batch.is_some() && !plan_only)?;

    // GH-502: Check batch before plan_only so --batch --plan works
    if let Some(schemes) = batch {
        if plan_only {
            return run_batch_plan(file, schemes, format, json_output);
        }
        let output_path = output_path.ok_or_else(|| {
            CliError::ValidationFailed("--output is required for batch quantization".to_string())
        })?;
        return run_batch(file, schemes, output_path, force, json_output);
    }

    if plan_only {
        return run_plan(file, quant_scheme, format, json_output);
    }

    let output_path = output_path.ok_or_else(|| {
        CliError::ValidationFailed("--output is required (unless --plan is used)".to_string())
    })?;

    check_output_format(format, quant_scheme, output_path)?;
    check_overwrite_protection(output_path, force)?;
    print_quantize_header(file, quant_scheme, output_path, json_output);

    let output_ext = resolve_output_format(format, output_path);
    if output_ext == "gguf" {
        return quantize_to_gguf(file, quant_scheme, output_path, json_output);
    }

    let result = run_apr_quantize(file, quant_scheme, output_path, json_output);
    contract_post_quantize_precision_bound!(&());
    result
}

/// F-CONV-064: Overwrite protection check.
fn check_overwrite_protection(output_path: &Path, force: bool) -> Result<()> {
    crate::error::refuse_overwrite(output_path, force)
}

/// Print header for quantize command (no-op in JSON mode).
fn print_quantize_header(file: &Path, scheme: QuantScheme, output_path: &Path, json: bool) {
    if !json {
        output::header("APR Quantize");
        println!(
            "{}",
            output::kv_table(&[
                ("Input", file.display().to_string()),
                ("Scheme", format!("{scheme:?}")),
                ("Output", output_path.display().to_string()),
            ])
        );
        println!();
    }
}

/// Determine output format from explicit flag or file extension.
fn resolve_output_format<'a>(format: Option<&'a str>, output_path: &'a Path) -> &'a str {
    format.unwrap_or_else(|| {
        output_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("apr")
    })
}

/// Run APR-native quantization via apr_convert.
#[allow(clippy::disallowed_methods)]
fn run_apr_quantize(
    file: &Path,
    scheme: QuantScheme,
    output_path: &Path,
    json_output: bool,
) -> Result<()> {
    if !json_output {
        output::pipeline_stage("Quantizing", output::StageStatus::Running);
    }

    let options = ConvertOptions {
        quantize: Some(scheme.into()),
        compress: None,
        validate: true,
    };

    match apr_convert(file, output_path, options) {
        Ok(report) => {
            print_apr_quantize_result(file, output_path, scheme, &report, json_output);
            Ok(())
        }
        Err(e) => {
            if !json_output {
                println!();
                println!("  {}", output::badge_fail("Quantization failed"));
            }
            Err(CliError::ValidationFailed(e.to_string()))
        }
    }
}

/// Print APR quantization result (JSON or human-readable).
#[allow(clippy::disallowed_methods)]
fn print_apr_quantize_result(
    file: &Path,
    output_path: &Path,
    scheme: QuantScheme,
    report: &aprender::format::ConvertReport,
    json_output: bool,
) {
    if json_output {
        let json = serde_json::json!({
            "status": "success",
            "input": file.display().to_string(),
            "output": output_path.display().to_string(),
            "scheme": format!("{scheme:?}"),
            "original_size": report.original_size,
            "quantized_size": report.converted_size,
            "reduction_ratio": report.reduction_ratio,
            "tensor_count": report.tensor_count,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        println!();
        output::subheader("Quantization Report");
        println!(
            "{}",
            output::kv_table(&[
                ("Original size", format_size(report.original_size, BINARY)),
                ("Quantized size", format_size(report.converted_size, BINARY)),
                ("Tensors", output::count_fmt(report.tensor_count)),
                (
                    "Reduction",
                    format!(
                        "{} ({:.2}x)",
                        report.reduction_percent(),
                        report.reduction_ratio
                    ),
                ),
            ])
        );
        println!();
        println!("  {}", output::badge_pass("Quantization successful"));
    }
}

/// Run quantization in planning mode (estimate only)
#[allow(clippy::disallowed_methods)]
fn run_plan(
    file: &Path,
    scheme: QuantScheme,
    format: Option<&str>,
    json_output: bool,
) -> Result<()> {
    let file_size = std::fs::metadata(file)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot read model file: {e}")))?
        .len();

    let (input_size, output_size, reduction) = estimate_sizes(file, file_size, scheme)?;
    let output_format = format.unwrap_or("apr");

    // GH-434 / ALB-093: Large APR+Q4K uses the streaming path — peak is bounded
    // by the largest tensor (F32 dequant + Q4K output), not input + output.
    let streaming_peak = if matches!(scheme, QuantScheme::Q4K) {
        streaming_quantize_peak_estimate(file)
    } else {
        None
    };
    let peak_memory = streaming_peak.unwrap_or(input_size + output_size);
    let path_mode = if streaming_peak.is_some() {
        "streaming"
    } else {
        "full-load"
    };

    if json_output {
        let json = serde_json::json!({
            "plan": true,
            "input": file.display().to_string(),
            "input_size": input_size,
            "estimated_output_size": output_size,
            "reduction_ratio": reduction,
            "scheme": format!("{scheme:?}"),
            "output_format": output_format,
            "peak_memory_estimate": peak_memory,
            "path": path_mode,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        output::header("APR Quantize — Plan");
        println!(
            "{}",
            output::kv_table(&[
                ("Input", file.display().to_string()),
                ("Input size", format_size(input_size, BINARY)),
                ("Scheme", format!("{scheme:?}")),
                ("Output format", output_format.to_string()),
                ("Estimated output", format_size(output_size, BINARY)),
                ("Reduction", format!("{reduction:.2}x")),
                ("Peak memory", format_size(peak_memory, BINARY)),
                ("Path", path_mode.to_string()),
            ])
        );
        println!();
        println!(
            "  {} Run without --plan to execute quantization.",
            output::badge_info("INFO")
        );
    }

    Ok(())
}

/// Run batch planning mode — show plans for all schemes (GH-502)
#[allow(clippy::disallowed_methods)]
fn run_batch_plan(
    file: &Path,
    schemes: &str,
    format: Option<&str>,
    json_output: bool,
) -> Result<()> {
    let scheme_list: Vec<&str> = schemes.split(',').map(str::trim).collect();
    if scheme_list.is_empty() {
        return Err(CliError::ValidationFailed(
            "No quantization schemes specified for batch mode".to_string(),
        ));
    }

    let parsed: Vec<QuantScheme> = scheme_list
        .iter()
        .map(|s| s.parse::<QuantScheme>().map_err(CliError::ValidationFailed))
        .collect::<Result<Vec<_>>>()?;

    let file_size = std::fs::metadata(file)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot read model file: {e}")))?
        .len();

    let output_format = format.unwrap_or("apr");

    if json_output {
        let mut plans = Vec::with_capacity(scheme_list.len());
        for (name, scheme) in scheme_list.iter().zip(parsed.iter()) {
            let (input_size, output_size, reduction) = estimate_sizes(file, file_size, *scheme)?;
            plans.push(serde_json::json!({
                "scheme": name,
                "input_size": input_size,
                "estimated_output_size": output_size,
                "reduction_ratio": reduction,
                "peak_memory_estimate": input_size + output_size,
            }));
        }
        let json = serde_json::json!({
            "plan": true,
            "batch": true,
            "input": file.display().to_string(),
            "output_format": output_format,
            "schemes": plans,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        let mut rows = Vec::with_capacity(scheme_list.len());
        for (name, scheme) in scheme_list.iter().zip(parsed.iter()) {
            let (_input_size, output_size, reduction) = estimate_sizes(file, file_size, *scheme)?;
            rows.push((name, output_size, reduction));
        }
        output::header("APR Quantize — Batch Plan");
        println!("  Input: {}", file.display());
        println!("  Input size: {}", format_size(file_size, BINARY));
        println!("  Output format: {output_format}");
        println!();

        for (name, output_size, reduction) in rows {
            println!(
                "  {name:<8} → {}  ({reduction:.2}x reduction, peak memory: {})",
                format_size(output_size, BINARY),
                format_size(file_size + output_size, BINARY),
            );
        }
        println!();
        println!(
            "  {} Run without --plan to execute batch quantization.",
            output::badge_info("INFO")
        );
    }

    Ok(())
}

/// Run batch quantization (multiple schemes)
fn run_batch(
    file: &Path,
    schemes: &str,
    output_dir: &Path,
    force: bool,
    json_output: bool,
) -> Result<()> {
    let scheme_list: Vec<&str> = schemes.split(',').map(str::trim).collect();
    if scheme_list.is_empty() {
        return Err(CliError::ValidationFailed(
            "No quantization schemes specified for batch mode".to_string(),
        ));
    }

    let parsed: Vec<QuantScheme> = scheme_list
        .iter()
        .map(|s| s.parse::<QuantScheme>().map_err(CliError::ValidationFailed))
        .collect::<Result<Vec<_>>>()?;

    ensure_output_dir(output_dir)?;

    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("apr");

    // GH-482: Check overwrite protection for all output files before processing
    for scheme_name in &scheme_list {
        let output_file = output_dir.join(format!("{stem}-{scheme_name}.{ext}"));
        check_overwrite_protection(&output_file, force)?;
    }

    print_batch_header(file, &scheme_list, output_dir, json_output);

    let mut results = Vec::new();

    for (scheme_name, scheme) in scheme_list.iter().zip(parsed.iter()) {
        let output_file = output_dir.join(format!("{stem}-{scheme_name}.{ext}"));
        let ok = run_batch_single(file, scheme_name, *scheme, &output_file, force, json_output)?;
        results.push(ok);
    }

    print_batch_summary(&results, json_output);
    Ok(())
}

/// Ensure the batch output directory exists.
fn ensure_output_dir(output_dir: &Path) -> Result<()> {
    if !output_dir.exists() {
        std::fs::create_dir_all(output_dir).map_err(|e| {
            CliError::ValidationFailed(format!(
                "Cannot create output directory '{}': {e}",
                output_dir.display()
            ))
        })?;
    }
    Ok(())
}

/// Print batch mode header (no-op in JSON mode).
fn print_batch_header(file: &Path, schemes: &[&str], output_dir: &Path, json: bool) {
    if !json {
        output::header("APR Quantize — Batch");
        println!("  Input: {}", file.display());
        println!("  Schemes: {}", schemes.join(", "));
        println!("  Output: {}/", output_dir.display());
        println!();
    }
}

/// Run a single batch quantization step. Returns Ok(true) on success, Ok(false) on force-skip.
fn run_batch_single(
    file: &Path,
    scheme_name: &str,
    scheme: QuantScheme,
    output_file: &Path,
    force: bool,
    json_output: bool,
) -> Result<bool> {
    if !json_output {
        output::pipeline_stage(
            &format!("Quantizing {scheme_name}"),
            output::StageStatus::Running,
        );
    }

    let options = ConvertOptions {
        quantize: Some(scheme.into()),
        compress: None,
        validate: true,
    };

    match apr_convert(file, output_file, options) {
        Ok(report) => {
            if !json_output {
                println!(
                    "    {} {} → {} ({:.2}x)",
                    output::badge_pass("OK"),
                    format_size(report.original_size, BINARY),
                    format_size(report.converted_size, BINARY),
                    report.reduction_ratio,
                );
            }
            Ok(true)
        }
        Err(e) => {
            if !json_output {
                println!("    {} {e}", output::badge_fail("FAIL"));
            }
            if !force {
                return Err(CliError::ValidationFailed(format!(
                    "Batch quantization failed at scheme {scheme_name}: {e}"
                )));
            }
            Ok(false)
        }
    }
}

/// Print batch completion summary.
fn print_batch_summary(results: &[bool], json_output: bool) {
    if !json_output {
        println!();
        let success_count = results.iter().filter(|ok| **ok).count();
        println!(
            "  {} {}/{} quantizations completed",
            if success_count == results.len() {
                output::badge_pass("DONE")
            } else {
                output::badge_warn("PARTIAL")
            },
            success_count,
            results.len()
        );
    }
}

/// Quantize to GGUF format (via export pipeline)
fn quantize_to_gguf(
    file: &Path,
    scheme: QuantScheme,
    output_path: &Path,
    json_output: bool,
) -> Result<()> {
    // GGUF export uses the export pipeline with quantization
    use aprender::format::{apr_export, ExportFormat, ExportOptions};

    if !json_output {
        output::pipeline_stage("Quantizing to GGUF", output::StageStatus::Running);
    }

    let options = ExportOptions {
        format: ExportFormat::Gguf,
        quantize: Some(scheme.into()),
        include_tokenizer: false,
        include_config: false,
        ..Default::default()
    };

    match apr_export(file, output_path, options) {
        Ok(report) => {
            if !json_output {
                println!();
                output::subheader("GGUF Quantization Report");
                println!(
                    "{}",
                    output::kv_table(&[
                        ("Original size", format_size(report.original_size, BINARY)),
                        ("GGUF size", format_size(report.exported_size, BINARY)),
                        ("Tensors", output::count_fmt(report.tensor_count)),
                        ("Format", "GGUF".to_string()),
                    ])
                );
                println!();
                println!("  {}", output::badge_pass("GGUF quantization successful"));
            }
            Ok(())
        }
        Err(e) => {
            if !json_output {
                println!();
                println!("  {}", output::badge_fail("GGUF quantization failed"));
            }
            Err(CliError::ValidationFailed(e.to_string()))
        }
    }
}

include!("quantize_quant_scheme.rs");
