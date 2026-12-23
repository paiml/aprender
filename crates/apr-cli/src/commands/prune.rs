//! Prune command implementation (GH-247)
//!
//! Zeroes small weights (magnitude) or removes whole layers (depth).
//!
//! # Example
//!
//! ```bash
//! apr prune model.apr --method depth --remove-layers 20-24 -o pruned.apr
//! apr prune model.apr --method magnitude --sparsity 0.5 -o pruned.apr
//! apr prune model.apr --analyze --json
//! ```

use crate::error::{CliError, Result};
use crate::output;
use aprender::format::v2::{AprV2Header, AprV2Metadata, HEADER_SIZE_V2};
use std::io::{Read as _, Seek, SeekFrom};
use std::path::Path;

/// Pruning method selection
#[derive(Debug, Clone, Copy, Default)]
pub enum PruneMethod {
    /// Unstructured magnitude pruning (zero out small weights)
    #[default]
    Magnitude,
    /// Structured pruning (remove attention heads / MLP neurons)
    Structured,
    /// Depth pruning (remove entire layers)
    Depth,
    /// Width pruning (reduce hidden dimensions)
    Width,
    /// Wanda pruning (weights and activations)
    Wanda,
    /// SparseGPT pruning
    SparseGpt,
}

impl std::str::FromStr for PruneMethod {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "magnitude" | "mag" => Ok(Self::Magnitude),
            "structured" | "struct" => Ok(Self::Structured),
            "depth" | "layer" => Ok(Self::Depth),
            "width" | "hidden" => Ok(Self::Width),
            "wanda" => Ok(Self::Wanda),
            "sparsegpt" | "sparse_gpt" => Ok(Self::SparseGpt),
            _ => Err(format!(
                "Unknown pruning method: {s}. Supported: magnitude, depth"
            )),
        }
    }
}

/// Validate prune command parameters (target ratio, sparsity, method).
fn validate_prune_params(
    file: &Path,
    method: &str,
    target_ratio: f32,
    sparsity: f32,
) -> Result<PruneMethod> {
    if !file.exists() {
        return Err(CliError::FileNotFound(file.to_path_buf()));
    }
    let prune_method: PruneMethod = method.parse().map_err(CliError::ValidationFailed)?;
    if !matches!(prune_method, PruneMethod::Magnitude | PruneMethod::Depth) {
        return Err(not_implemented(method));
    }
    if !(target_ratio > 0.0 && target_ratio < 1.0) {
        return Err(CliError::ValidationFailed(format!(
            "Target ratio must be between 0 and 1 (exclusive), got {target_ratio}"
        )));
    }
    if !(0.0..=1.0).contains(&sparsity) {
        return Err(CliError::ValidationFailed(format!(
            "Sparsity must be between 0 and 1, got {sparsity}"
        )));
    }
    Ok(prune_method)
}

/// Prune writes APR, with the metadata of an APR input: refuse anything else first.
fn check_prune_files(file: &Path, out: Option<&Path>) -> Result<()> {
    let apr = Path::new("out.apr");
    aprender::format::converter::check_merge_output(file, apr)
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
    match out.filter(|o| o.extension().is_none_or(|e| e != "apr")) {
        Some(o) => Err(CliError::ValidationFailed(format!(
            "prune writes APR only; use a .apr output instead of {}",
            o.display()
        ))),
        None => Ok(()),
    }
}

fn not_implemented(method: &str) -> CliError {
    CliError::ValidationFailed(format!(
        "--method {method} is not implemented. Use --method magnitude (zeroes small weights) \
         or --method depth --remove-layers <N-M> (removes whole layers)."
    ))
}

/// Print the configuration summary table before pruning.
#[allow(clippy::disallowed_methods)]
fn print_config_table(
    file: &Path,
    out: &Path,
    prune_method: PruneMethod,
    target_ratio: f32,
    sparsity: f32,
    remove_layers: Option<&str>,
    calibration: Option<&Path>,
) {
    output::header("APR Prune");
    let mut pairs = vec![
        ("Input", file.display().to_string()),
        ("Method", format!("{prune_method:?}")),
        ("Target ratio", format!("{target_ratio:.2}")),
        ("Output", out.display().to_string()),
    ];
    if sparsity > 0.0 {
        pairs.push(("Sparsity", format!("{sparsity:.2}")));
    }
    if let Some(layers) = remove_layers {
        pairs.push(("Remove layers", layers.to_string()));
    }
    if let Some(cal) = calibration {
        pairs.push(("Calibration", cal.display().to_string()));
    }
    println!("{}", output::kv_table(&pairs));
    println!();
}

/// Validate method-specific arguments so ignored flags are refused before work.
fn validate_method_args(
    prune_method: PruneMethod,
    sparsity: f32,
    remove_layers: Option<&str>,
) -> Result<()> {
    match prune_method {
        PruneMethod::Depth => {
            if remove_layers.is_none() {
                return Err(CliError::ValidationFailed(
                    "Depth pruning requires --remove-layers (e.g., --remove-layers 20-24)"
                        .to_string(),
                ));
            }
            if sparsity > 0.0 {
                return Err(CliError::ValidationFailed(
                    "--sparsity only applies to --method magnitude; --method depth removes \
                     whole layers via --remove-layers"
                        .to_string(),
                ));
            }
        }
        PruneMethod::Magnitude if remove_layers.is_some() => {
            return Err(CliError::ValidationFailed(
                "--remove-layers only applies to --method depth, not magnitude".to_string(),
            ));
        }
        _ => {}
    }
    Ok(())
}

/// Run the prune command
#[allow(clippy::too_many_arguments)]
#[allow(clippy::disallowed_methods)]
#[provable_contracts_macros::contract(
    "apr-cli-operations-v1",
    equation = "mutating_output_contract"
)]
pub(crate) fn run(
    file: &Path,
    method: &str,
    target_ratio: f32,
    sparsity: f32,
    output_path: Option<&Path>,
    remove_layers: Option<&str>,
    analyze_only: bool,
    plan_only: bool,
    calibration: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    contract_pre_exit_code_on_failure!();
    let prune_method = validate_prune_params(file, method, target_ratio, sparsity)?;

    // GH-513: Reject --calibration since calibration-aware pruning is not yet implemented
    if calibration.is_some() {
        return Err(CliError::ValidationFailed(
            "--calibration is not yet implemented. Use magnitude or depth pruning without calibration data.".to_string(),
        ));
    }

    // Analyze mode
    if analyze_only {
        return run_analyze(file, prune_method, json_output);
    }

    // Plan mode. Depth pruning needs --remove-layers to estimate anything, and
    // the run would reject the same invocation — so reject it here too rather
    // than print a plan for a command that cannot execute.
    if plan_only {
        validate_method_args(prune_method, sparsity, remove_layers)?;
        check_prune_files(file, output_path)?;
        return run_plan(
            file,
            prune_method,
            target_ratio,
            sparsity,
            remove_layers,
            json_output,
        );
    }

    let out = output_path.ok_or_else(|| {
        CliError::ValidationFailed(
            "Output path required. Use -o <path> to specify output.".to_string(),
        )
    })?;

    validate_method_args(prune_method, sparsity, remove_layers)?;
    check_prune_files(file, Some(out))?;

    if !json_output {
        print_config_table(
            file,
            out,
            prune_method,
            target_ratio,
            sparsity,
            remove_layers,
            calibration,
        );
    }

    if !json_output {
        output::pipeline_stage("Pruning", output::StageStatus::Running);
    }

    let prune_result = execute_pruning(
        file,
        prune_method,
        target_ratio,
        sparsity,
        remove_layers,
        out,
    )?;

    if !json_output {
        output::pipeline_stage("Pruning", output::StageStatus::Done);
    }

    print_prune_output(
        file,
        out,
        prune_method,
        target_ratio,
        sparsity,
        &prune_result,
        json_output,
    );

    contract_post_exit_code_on_failure!(&());
    Ok(())
}

/// Result of the pruning operation, containing all metrics needed for output.
struct PruneResult {
    file_size: u64,
    output_size: u64,
    original_count: usize,
    pruned_count: usize,
    original_params: usize,
    pruned_params: usize,
    zeros: usize,
}

/// Load model, apply pruning, and write the output file.
fn execute_pruning(
    file: &Path,
    prune_method: PruneMethod,
    target_ratio: f32,
    sparsity: f32,
    remove_layers: Option<&str>,
    out: &Path,
) -> Result<PruneResult> {
    let file_size = std::fs::metadata(file)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot read model: {e}")))?
        .len();

    // GH-608: Load all tensors in a single pass via load_model_tensors.
    // Previously called load_tensor_f32 per tensor, each re-reading the entire file
    // — O(N * filesize) I/O. For 1.1GB GGUF + 339 tensors = ~370GB disk reads (~2h).
    // Now uses the same single-read path as `apr merge` (~28s).
    use aprender::format::converter::load_model_tensors;
    let tensors = load_model_tensors(file)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load model: {e}")))?;

    let original_count = tensors.len();
    let original_params: usize = tensors
        .values()
        .map(|(data, _shape): &(Vec<f32>, Vec<usize>)| data.len())
        .sum();

    let pruned_tensors = apply_pruning(
        &tensors,
        prune_method,
        target_ratio,
        sparsity,
        remove_layers,
    )?;

    let pruned_count = pruned_tensors.len();
    let pruned_params: usize = pruned_tensors
        .values()
        .map(|(data, _shape): &(Vec<f32>, Vec<usize>)| data.len())
        .sum();
    let zeros: usize = pruned_tensors
        .values()
        .map(|(data, _shape): &(Vec<f32>, Vec<usize>)| data.iter().filter(|v| **v == 0.0).count())
        .sum();

    let bytes = write_pruned_model(
        file,
        prune_method,
        target_ratio,
        sparsity,
        &pruned_tensors,
        out,
    )?;
    let output_size = bytes.len() as u64;

    Ok(PruneResult {
        file_size,
        output_size,
        original_count,
        pruned_count,
        original_params,
        pruned_params,
        zeros,
    })
}

/// Effective fraction of weights to zero.
///
/// `--sparsity` and `--target-ratio` are two knobs for the same quantity. An explicit
/// `--sparsity` (> 0) is the user's requested fraction and takes precedence; otherwise we
/// fall back to `--target-ratio` (default 0.5). Previously this was
/// `sparsity.max(target_ratio)`, which silently RAISED any `--sparsity` below the 0.5
/// `--target-ratio` default — e.g. `--sparsity 0.3` pruned 50%, not 30%, while the output
/// metadata still stamped `pruning_sparsity = 0.3` (a self-contradicting, over-pruned model).
fn effective_prune_fraction(target_ratio: f32, sparsity: f32) -> f32 {
    if sparsity > 0.0 {
        sparsity
    } else {
        target_ratio
    }
}

/// Apply the selected pruning method to the tensor map.
#[allow(clippy::type_complexity)]
fn apply_pruning(
    tensors: &std::collections::BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    prune_method: PruneMethod,
    target_ratio: f32,
    sparsity: f32,
    remove_layers: Option<&str>,
) -> Result<std::collections::BTreeMap<String, (Vec<f32>, Vec<usize>)>> {
    let frac = effective_prune_fraction(target_ratio, sparsity);
    match prune_method {
        PruneMethod::Magnitude => Ok(prune_magnitude(tensors, frac)),
        PruneMethod::Depth => {
            let layers = remove_layers.expect("validated above");
            prune_depth(tensors, layers)
        }
        other => Err(not_implemented(&format!("{other:?}").to_lowercase())),
    }
}

/// Write the pruned tensors as APR, keeping the source's architecture and tokenizer.
fn write_pruned_model(
    source_file: &Path,
    prune_method: PruneMethod,
    target_ratio: f32,
    sparsity: f32,
    pruned_tensors: &std::collections::BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    out: &Path,
) -> Result<Vec<u8>> {
    let layers = pruned_tensors.keys().filter_map(|n| layer_index(n));
    let num_layers = layers.map(|(_, layer)| layer + 1).max();
    aprender::format::converter::write_apr_keeping_metadata(
        source_file,
        pruned_tensors,
        out,
        |metadata| {
            if matches!(prune_method, PruneMethod::Depth) {
                metadata.num_layers = num_layers.or(metadata.num_layers);
            }
            metadata.custom.insert(
                "pruning_method".to_string(),
                serde_json::Value::String(format!("{prune_method:?}")),
            );
            if let Some(n) = serde_json::Number::from_f64(f64::from(target_ratio)) {
                metadata
                    .custom
                    .insert("pruning_ratio".to_string(), serde_json::Value::Number(n));
            }
            if let Some(n) = serde_json::Number::from_f64(f64::from(sparsity)) {
                metadata
                    .custom
                    .insert("pruning_sparsity".to_string(), serde_json::Value::Number(n));
            }
            metadata.custom.insert(
                "source_file".to_string(),
                serde_json::Value::String(source_file.display().to_string()),
            );
        },
    )
    .map_err(|e| CliError::ValidationFailed(format!("Failed to write pruned model: {e}")))?;
    Ok(std::fs::read(out)?)
}

/// Print pruning results as JSON or human-readable table.
#[allow(clippy::disallowed_methods)]
fn print_prune_output(
    file: &Path,
    out: &Path,
    prune_method: PruneMethod,
    target_ratio: f32,
    sparsity: f32,
    result: &PruneResult,
    json_output: bool,
) {
    if json_output {
        let json = serde_json::json!({
            "status": "completed",
            "input": file.display().to_string(),
            "output": out.display().to_string(),
            "method": format!("{prune_method:?}"),
            "target_ratio": target_ratio,
            "sparsity": sparsity,
            "input_size": result.file_size,
            "output_size": result.output_size,
            "tensors": result.pruned_count,
            "original_params": result.original_params,
            "pruned_params": result.pruned_params,
            "zero_params": result.zeros,
            "actual_sparsity": if result.pruned_params > 0 { result.zeros as f64 / result.pruned_params as f64 } else { 0.0 },
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        println!();
        output::subheader("Pruning Complete");
        println!(
            "{}",
            output::kv_table(&[
                (
                    "Input size",
                    humansize::format_size(result.file_size, humansize::BINARY)
                ),
                (
                    "Output size",
                    humansize::format_size(result.output_size, humansize::BINARY)
                ),
                (
                    "Tensors",
                    format!("{} → {}", result.original_count, result.pruned_count)
                ),
                (
                    "Parameters",
                    format!("{} → {}", result.original_params, result.pruned_params)
                ),
                (
                    "Zeros",
                    format!(
                        "{} ({:.1}%)",
                        result.zeros,
                        if result.pruned_params > 0 {
                            result.zeros as f64 / result.pruned_params as f64 * 100.0
                        } else {
                            0.0
                        }
                    )
                ),
                ("Output", out.display().to_string()),
            ])
        );
    }
}

/// Analyze model for pruning opportunities
#[allow(clippy::disallowed_methods)]
fn run_analyze(file: &Path, method: PruneMethod, json_output: bool) -> Result<()> {
    let file_size = std::fs::metadata(file)
        .map_err(|e| CliError::ValidationFailed(format!("Cannot read model: {e}")))?
        .len();

    // Read actual parameter count from model metadata (GH-499)
    let estimated_params = read_param_count(file).unwrap_or_else(|_| {
        // Fallback: estimate from file size assuming F32 (4 bytes/param)
        file_size / 4
    });

    if json_output {
        let json = serde_json::json!({
            "analysis": true,
            "input": file.display().to_string(),
            "file_size": file_size,
            "estimated_params": estimated_params,
            "method": format!("{method:?}"),
            "recommendations": [
                {"ratio": 0.2, "description": "Conservative (minimal quality loss)"},
                {"ratio": 0.5, "description": "Balanced (moderate compression)"},
                {"ratio": 0.8, "description": "Aggressive (significant quality loss)"},
            ],
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        output::header("APR Prune — Analysis");
        println!(
            "{}",
            output::kv_table(&[
                ("Input", file.display().to_string()),
                (
                    "File size",
                    humansize::format_size(file_size, humansize::BINARY),
                ),
                ("Est. parameters", format_params(estimated_params),),
                ("Method", format!("{method:?}")),
            ])
        );
        println!();
        output::subheader("Pruning Recommendations");
        println!("  20% — Conservative (minimal quality loss)");
        println!("  50% — Balanced (moderate compression)");
        println!("  80% — Aggressive (significant quality loss)");
        println!();
        println!(
            "  {} Use --target-ratio <0-1> to set pruning target.",
            output::badge_info("INFO"),
        );
    }

    Ok(())
}

/// Read param_count from APR v2 metadata header (GH-499)
fn read_param_count(file: &Path) -> Result<u64> {
    let mut reader = std::io::BufReader::new(std::fs::File::open(file).map_err(CliError::Io)?);
    let mut header_bytes = [0u8; HEADER_SIZE_V2];
    reader.read_exact(&mut header_bytes)?;
    let header = AprV2Header::from_bytes(&header_bytes)
        .map_err(|e| CliError::InvalidFormat(format!("Failed to parse header: {e}")))?;
    if header.metadata_size > 0 {
        reader
            .seek(SeekFrom::Start(header.metadata_offset))
            .map_err(CliError::Io)?;
        let mut meta_bytes = vec![0u8; header.metadata_size as usize];
        reader.read_exact(&mut meta_bytes)?;
        if let Ok(meta) = AprV2Metadata::from_json(&meta_bytes) {
            if meta.param_count > 0 {
                return Ok(meta.param_count);
            }
        }
    }
    Err(CliError::ValidationFailed(
        "No param_count in metadata".into(),
    ))
}

include!("prune_include_01.rs");

#[cfg(test)]
#[path = "prune_tests.rs"]
mod prune_tests;
