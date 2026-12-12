//! `#8542` item 4: `--checkpoint-format` honesty.
//!
//! The flag names the checkpoint files a training run writes, and a request for
//! any format the selected training path does not write is refused before any
//! model is loaded.

use crate::error::{CliError, Result};

/// Checkpoint format written by `InstructTrainer::save_checkpoint`
/// (`metadata.json` + `model.safetensors`, or `adapter.safetensors` on WGPU).
pub(crate) const INSTRUCT_WRITES: &str = "safetensors";

/// Checkpoint formats written by `ClassifyTrainer::save_checkpoint`
/// (`model.safetensors`, `model.apr`, and `model.adapter.apr`).
pub(crate) const CLASSIFY_WRITES: &str = "apr,safetensors";

fn parse(spec: &str) -> Result<(bool, bool)> {
    let (mut apr, mut safetensors) = (false, false);
    for raw in spec.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        match tok.as_str() {
            "apr" => apr = true,
            "safetensors" => safetensors = true,
            "both" => {
                apr = true;
                safetensors = true;
            }
            _ => {
                return Err(CliError::ValidationFailed(format!(
                    "--checkpoint-format \"{spec}\": unknown format \"{tok}\" \
                     (expected auto, or a comma-separated list of apr, safetensors, both)"
                )));
            }
        }
    }
    Ok((apr, safetensors))
}

/// Resolve a `--checkpoint-format` value against the canonical format list
/// `writes` that `path` actually produces.
pub(crate) fn resolve(spec: &str, writes: &str, path: &str) -> Result<String> {
    if spec.trim().eq_ignore_ascii_case("auto") {
        return Ok(writes.to_string());
    }
    if parse(spec)? == parse(writes)? {
        return Ok(writes.to_string());
    }
    Err(CliError::ValidationFailed(format!(
        "--checkpoint-format {spec}: the {path} trainer writes {writes} checkpoints only; \
         omit the flag (auto) or pass --checkpoint-format {writes}"
    )))
}

/// Resolve `--checkpoint-format` for a `finetune::run` invocation before any
/// model is loaded.
pub(crate) fn resolve_for_run(spec: &str, task: Option<&str>, merge_mode: bool) -> Result<String> {
    if merge_mode {
        return Ok(spec.to_string());
    }
    match task {
        Some("classify") => resolve(spec, CLASSIFY_WRITES, "--task classify"),
        _ => resolve(spec, INSTRUCT_WRITES, "LoRA/QLoRA"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_resolves_per_training_path() {
        assert_eq!(resolve_for_run("auto", None, false).unwrap(), "safetensors");
        assert_eq!(resolve_for_run("AUTO", None, false).unwrap(), "safetensors");
        assert_eq!(
            resolve_for_run("auto", Some("classify"), false).unwrap(),
            "apr,safetensors"
        );
        assert_eq!(
            resolve_for_run("AUTO", Some("classify"), false).unwrap(),
            "apr,safetensors"
        );
    }

    #[test]
    fn instruct_accepts_safetensors_and_refuses_apr() {
        assert_eq!(
            resolve_for_run("safetensors", None, false).unwrap(),
            "safetensors"
        );
        assert_eq!(
            resolve_for_run(" Safetensors ", None, false).unwrap(),
            "safetensors"
        );

        for bad in ["apr,safetensors", "apr"] {
            let err = resolve_for_run(bad, None, false).unwrap_err().to_string();
            assert!(err.contains("writes safetensors"), "{bad}: {err}");
        }
    }

    #[test]
    fn classify_accepts_both_orders_and_refuses_safetensors_only() {
        for ok in ["both", "safetensors,apr", "apr,safetensors"] {
            assert_eq!(
                resolve_for_run(ok, Some("classify"), false).unwrap(),
                "apr,safetensors"
            );
        }
        let err = resolve_for_run("safetensors", Some("classify"), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("writes apr,safetensors"), "{err}");
    }

    #[test]
    fn rejects_unknown_and_malformed_tokens() {
        for (spec, expected_tok) in [
            ("gguf", "\"gguf\""),
            ("", "\"\""),
            ("apr,", "\"\""),
            ("apr;safetensors", "\"apr;safetensors\""),
        ] {
            let err = resolve_for_run(spec, None, false).unwrap_err().to_string();
            assert!(err.contains(expected_tok), "{spec}: {err}");
        }
    }

    #[test]
    fn merge_mode_leaves_flag_untouched() {
        assert_eq!(resolve_for_run("apr", None, true).unwrap(), "apr");
    }
}
