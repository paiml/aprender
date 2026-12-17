//! QWEN4-001 Q4-CLI (#8079): `apr run` and `apr qa` CPU wiring for `qwen4exp` split-GGUF models.
#[cfg(feature = "inference")]
use crate::error::{CliError, Result};
#[cfg(feature = "inference")]
use std::path::Path;

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_arch(arch: &str) -> bool {
    realizar::gguf::qwen4exp_load::is_qwen4_gguf_arch(arch)
}

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_path(path: &Path) -> bool {
    super::model_header::gguf_arch_and_tensors(path).is_some_and(|(a, _)| is_qwen4_gguf_arch(&a))
}

#[cfg(feature = "inference")]
pub(crate) struct Qwen4CpuSession {
    runner: realizar::qwen4_cpu_runner::Qwen4CpuRunner,
    gguf: realizar::gguf::GGUFModel,
    n_vocab: u32,
}

#[cfg(feature = "inference")]
impl Qwen4CpuSession {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        use realizar::gguf::{GGUFHeader, GGUFModel, GGUF_MAGIC};
        use realizar::{qwen4_cpu_runner::Qwen4CpuRunner, qwen4_p1_state::MVP1_STATE_MAX_CTX};
        let runner = Qwen4CpuRunner::open(path, MVP1_STATE_MAX_CTX)
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU load failed: {e}")))?;
        let n_vocab = u32::try_from(runner.config().meta.n_vocab)
            .map_err(|_| CliError::ValidationFailed("Qwen4 n_vocab overflows u32".into()))?;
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
        Ok(Self {
            runner,
            gguf,
            n_vocab,
        })
    }

    pub(crate) fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, String, usize, f64)> {
        use realizar::qwen4_p1_state::MVP1_STATE_MAX_CTX;
        if prompt.is_empty() {
            return Err(CliError::ValidationFailed(
                "Qwen4 prompt must not be empty".into(),
            ));
        }
        let prompt_tokens = self
            .gguf
            .encode(prompt)
            .filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| {
                CliError::ValidationFailed(
                    "Qwen4 tokenizer failed to encode prompt (missing tokenizer or token out of vocab)".into(),
                )
            })?;
        if prompt_tokens.len() >= MVP1_STATE_MAX_CTX {
            return Err(CliError::ValidationFailed(format!(
                "Qwen4 prompt length {} >= max context {MVP1_STATE_MAX_CTX}",
                prompt_tokens.len()
            )));
        }
        let start = std::time::Instant::now();
        let eos = self.gguf.eos_token_id().filter(|&e| e < self.n_vocab);
        let budget = max_tokens.min(MVP1_STATE_MAX_CTX - prompt_tokens.len());
        let generated = self
            .runner
            .generate_greedy(&prompt_tokens, budget, eos)
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU generate failed: {e}")))?;
        let text = self.gguf.decode(&generated);
        Ok((
            generated,
            text,
            prompt_tokens.len(),
            start.elapsed().as_secs_f64() * 1000.0,
        ))
    }
}

#[cfg(feature = "inference")]
pub(crate) fn run_qwen4_gguf_cpu(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
) -> Result<(Vec<u32>, String, usize, f64)> {
    Qwen4CpuSession::open(path)?.generate(prompt, max_tokens)
}

#[cfg(test)]
#[path = "qwen4_run_tests.rs"]
mod tests;
