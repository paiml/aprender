//! QWEN4-001 Q4-CLI (#8079): `apr run` and `apr qa` CPU wiring for `qwen4exp` split-GGUF models.
use crate::error::{CliError, Result};
use std::path::Path;

pub(crate) fn is_qwen4_gguf_arch(arch: &str) -> bool {
    let n: String = arch
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    matches!(n.as_str(), "qwen4exp" | "qwen4moe")
}

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_path(path: &Path) -> bool {
    super::model_header::gguf_arch_and_tensors(path).is_some_and(|(a, _)| is_qwen4_gguf_arch(&a))
}

#[cfg(feature = "inference")]
pub(crate) fn run_qwen4_gguf_cpu(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
) -> Result<(Vec<u32>, String, usize, f64)> {
    use realizar::gguf::{GGUFHeader, GGUFModel, GGUF_MAGIC};
    use realizar::{qwen4_cpu_runner::Qwen4CpuRunner, qwen4_p1_state::MVP1_STATE_MAX_CTX};
    let start = std::time::Instant::now();
    let mut runner = Qwen4CpuRunner::open(path, MVP1_STATE_MAX_CTX)
        .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU load failed: {e}")))?;
    let gguf = GGUFModel {
        header: GGUFHeader {
            magic: GGUF_MAGIC,
            version: 3,
            tensor_count: 0,
            metadata_count: 0,
        },
        metadata: runner.reader().metadata().clone(),
        tensors: Vec::new(),
        tensor_data_start: 0,
    };
    let n_vocab = runner.config().meta.n_vocab as u32;
    let prompt_tokens = gguf
        .encode(prompt)
        .filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < n_vocab))
        .unwrap_or_else(|| vec![gguf.bos_token_id().filter(|&b| b < n_vocab).unwrap_or(0)]);
    let eos = gguf.eos_token_id().filter(|&e| e < n_vocab);
    let budget = max_tokens.min(MVP1_STATE_MAX_CTX.saturating_sub(prompt_tokens.len()));
    let generated = runner
        .generate_greedy(&prompt_tokens, budget, eos)
        .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU generate failed: {e}")))?;
    let text = gguf.decode(&generated);
    Ok((
        generated,
        text,
        prompt_tokens.len(),
        start.elapsed().as_secs_f64() * 1000.0,
    ))
}

#[cfg(test)]
#[path = "qwen4_run_tests.rs"]
mod tests;
