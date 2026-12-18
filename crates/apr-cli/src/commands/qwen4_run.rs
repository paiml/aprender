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

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.gguf
            .encode(text)
            .filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| CliError::ValidationFailed("Qwen4 tokenizer encode failed".into()))
    }

    pub(crate) fn num_layers(&self) -> u64 {
        self.runner.config().meta.n_layer
    }
    pub(crate) fn vocab_size(&self) -> u32 {
        self.n_vocab
    }

    pub(crate) fn score_perplexity(&mut self, tokens: &[u32]) -> Result<(f32, f32)> {
        if tokens.len() < 2 {
            return Err(CliError::ValidationFailed("Need at least 2 tokens".into()));
        }
        self.runner.reset();
        let mut total_lp = 0.0f64;
        for w in tokens.windows(2) {
            let logits = self
                .runner
                .forward_token(w[0])
                .map_err(|e| CliError::ValidationFailed(format!("Qwen4 forward failed: {e}")))?;
            let target = *logits
                .get(w[1] as usize)
                .ok_or_else(|| CliError::ValidationFailed("target token out of vocab".into()))?;
            let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = logits
                .iter()
                .map(|&l| f64::from(l - max).exp())
                .sum::<f64>()
                .ln()
                + f64::from(max);
            total_lp += f64::from(target) - lse;
        }
        let ce = (-total_lp / (tokens.len() - 1) as f64) as f32;
        Ok((ce.exp(), ce))
    }

    pub(crate) fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, String, usize, f64)> {
        let (generated, m) = self.generate_timed(prompt, max_tokens)?;
        let text = self.gguf.decode(&generated);
        Ok((
            generated,
            text,
            m.prefill_tokens,
            m.prefill_ms + m.decode_ms,
        ))
    }

    /// Q4-VERB-05: Generate greedily while timing prefill (`pp`) and decode (`tg`) separately.
    #[rustfmt::skip]
    pub(crate) fn generate_timed(
        &mut self, prompt: &str, max_tokens: usize,
    ) -> Result<(Vec<u32>, crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics)> {
        use crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics;
        use realizar::qwen4_p1_state::MVP1_STATE_MAX_CTX;
        if prompt.is_empty() { return Err(CliError::ValidationFailed("Qwen4 prompt must not be empty".into())); }
        let prompt_tokens = self.gguf.encode(prompt).filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| CliError::ValidationFailed("Qwen4 tokenizer failed to encode prompt (missing tokenizer or token out of vocab)".into()))?;
        if prompt_tokens.len() >= MVP1_STATE_MAX_CTX {
            return Err(CliError::ValidationFailed(format!("Qwen4 prompt length {} >= max context {MVP1_STATE_MAX_CTX}", prompt_tokens.len())));
        }
        let (eos, budget) = (self.gguf.eos_token_id().filter(|&e| e < self.n_vocab), max_tokens.min(MVP1_STATE_MAX_CTX - prompt_tokens.len()));
        self.runner.reset();
        let t_prefill = std::time::Instant::now();
        let mut last_logits = Vec::new();
        for &tok in &prompt_tokens {
            last_logits = self.runner.forward_token(tok).map_err(|e| CliError::ValidationFailed(format!("Qwen4 prefill failed: {e}")))?;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let t_decode = std::time::Instant::now();
        let mut generated = Vec::with_capacity(budget);
        let argmax = |ls: &[f32]| ls.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map_or(0, |(i, _)| i as u32);
        if budget > 0 {
            let mut next = argmax(&last_logits);
            generated.push(next);
            while generated.len() < budget && eos != Some(next) {
                let logits = self.runner.forward_token(next).map_err(|e| CliError::ValidationFailed(format!("Qwen4 decode failed: {e}")))?;
                next = argmax(&logits);
                generated.push(next);
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let metrics = Qwen4BenchMetrics::from_phases(prompt_tokens.len(), prefill_ms, generated.len(), decode_ms)
            .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
        Ok((generated, metrics))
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
