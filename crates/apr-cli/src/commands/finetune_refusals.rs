//! `apr finetune` refuses, by name and before any work, an option it would otherwise drop (#6532).

use super::finetune::{cli_lora_alpha_or, FinetuneMethod};
use crate::error::{CliError, Result};
use entrenar::finetune::instruct_pipeline::LoraModule;
use entrenar_lora::Method;
use std::path::Path;

fn refuse(msg: impl Into<String>) -> Result<()> {
    Err(CliError::ValidationFailed(msg.into()))
}

/// Options of a `finetune::run` invocation checked before any model is loaded.
pub(crate) struct RunOptions<'a> {
    pub(crate) merge_mode: bool,
    pub(crate) method: &'a str,
    pub(crate) rank: Option<u32>,
    pub(crate) lora_alpha: Option<f32>,
    pub(crate) lora_dropout: Option<f32>,
    pub(crate) target_modules: Option<&'a str>,
    pub(crate) lora_targets: &'a [LoraModule],
    pub(crate) plan_only: bool,
    pub(crate) data_path: Option<&'a Path>,
    pub(crate) adapter_path: Option<&'a Path>,
    pub(crate) epochs: u32,
    pub(crate) learning_rate: Option<f64>,
    pub(crate) model_size: Option<&'a str>,
    pub(crate) task: Option<&'a str>,
    pub(crate) num_classes: usize,
    pub(crate) checkpoint_format: &'a str,
    pub(crate) oversample: bool,
    pub(crate) max_seq_len: Option<usize>,
    pub(crate) quantize_nf4: bool,
    pub(crate) gpus: Option<&'a str>,
    pub(crate) gpu_backend: &'a str,
    pub(crate) role: Option<&'a str>,
    pub(crate) bind: Option<&'a str>,
    pub(crate) coordinator: Option<&'a str>,
    pub(crate) expect_workers: Option<usize>,
    pub(crate) wait_gpu: u64,
    pub(crate) adapters: &'a [String],
    pub(crate) adapters_config: Option<&'a Path>,
    pub(crate) experimental_mps: bool,
}

/// Validate options for either `--merge` or a training/planning run.
pub(crate) fn check_run_options(o: &RunOptions<'_>) -> Result<()> {
    if o.merge_mode {
        check_merge_options(o)
    } else {
        check_train_options(o)
    }
}

fn distributed_flag(o: &RunOptions<'_>) -> Option<&'static str> {
    let flags = [
        (o.role.is_some(), "--role"),
        (o.bind.is_some(), "--bind"),
        (o.coordinator.is_some(), "--coordinator"),
        (o.expect_workers.is_some(), "--expect-workers"),
    ];
    flags
        .into_iter()
        .find_map(|(set, flag)| set.then_some(flag))
}

fn check_merge_options(o: &RunOptions<'_>) -> Result<()> {
    if let Some(flag) = distributed_flag(o) {
        return refuse(format!(
            "{flag} is not used with --merge. Omit {flag}, or drop --merge to train"
        ));
    }
    let flags = [
        (!o.method.eq_ignore_ascii_case("auto"), "-m/--method"),
        (o.rank.is_some(), "--rank"),
        (o.lora_alpha.is_some(), "--lora-alpha"),
        (o.lora_dropout.is_some(), "--lora-dropout"),
        (o.target_modules.is_some(), "--target-modules"),
        (o.plan_only, "--plan"),
        (o.data_path.is_some(), "--data"),
        (o.learning_rate.is_some(), "--learning-rate"),
        (o.model_size.is_some(), "--model-size"),
        (o.task.is_some(), "--task"),
        (
            !o.checkpoint_format.eq_ignore_ascii_case("auto"),
            "--checkpoint-format",
        ),
        (o.oversample, "--oversample"),
        (o.max_seq_len.is_some(), "--max-seq-len"),
        (o.quantize_nf4, "--quantize-nf4"),
        (o.gpus.is_some(), "--gpus"),
        (o.gpu_backend != "auto", "--gpu-backend"),
        (o.wait_gpu > 0, "--wait-gpu"),
        (!o.adapters.is_empty(), "--adapters"),
        (o.adapters_config.is_some(), "--adapters-config"),
        (o.experimental_mps, "--experimental-mps"),
    ];
    for (present, flag) in flags {
        if present {
            return refuse(format!(
                "{flag} is not used with --merge. Omit {flag}, or drop --merge to train"
            ));
        }
    }
    Ok(())
}

fn check_train_options(o: &RunOptions<'_>) -> Result<()> {
    let method: FinetuneMethod = o.method.parse().map_err(CliError::ValidationFailed)?;
    if let Some(other) = o.task.filter(|t| !matches!(*t, "classify" | "instruct")) {
        return refuse(format!(
            "--task '{other}' is not supported. Omit --task for LoRA/QLoRA, \
             or use --task classify"
        ));
    }
    if !crate::FINETUNE_GPU_BACKEND_VALUES.contains(&o.gpu_backend) {
        return refuse(format!(
            "--gpu-backend '{}' is not supported. Use one of: {}",
            o.gpu_backend,
            crate::FINETUNE_GPU_BACKEND_VALUES.join(", "),
        ));
    }
    if let Some(lr) = o.learning_rate.filter(|lr| !(lr.is_finite() && *lr > 0.0)) {
        return refuse(format!(
            "--learning-rate must be positive and finite, got {lr}"
        ));
    }
    cli_lora_alpha_or(1.0, o.lora_alpha)?;
    let classify = o.task == Some("classify");
    if let Some(flag) = distributed_flag(o).filter(|_| !classify) {
        return refuse(format!("{flag} is only accepted with --task classify"));
    }
    check_train_rules(o, method, classify)
}

fn check_train_rules(o: &RunOptions<'_>, method: FinetuneMethod, classify: bool) -> Result<()> {
    let checks = [
        (
            matches!(method, FinetuneMethod::Full),
            "-m full is not available: apr finetune trains LoRA adapters only and cannot \
             update the full weights. Use -m lora (or -m qlora)",
        ),
        (
            o.rank == Some(0),
            "--rank 0 leaves nothing to train. Use a rank of 1 or more",
        ),
        (o.epochs == 0, "--epochs 0 trains nothing. Use 1 or more"),
        (
            o.max_seq_len == Some(0),
            "--max-seq-len 0 leaves no token window. Use 1 or more",
        ),
        (
            o.adapter_path.is_some(),
            "--adapter is only used with --merge",
        ),
        (
            classify && matches!(method, FinetuneMethod::QLoRA),
            "-m qlora is not available with --task classify. Use -m lora",
        ),
        (
            classify && o.num_classes < 2,
            "--num-classes must be at least 2 for --task classify",
        ),
        (
            classify && o.lora_targets != LoraModule::default_targets(),
            "--target-modules: --task classify adapts q_proj,v_proj only. Leave the flag out",
        ),
        (
            !classify && o.oversample,
            "--oversample balances classes and needs --task classify",
        ),
        (
            !classify && o.quantize_nf4 && matches!(method, FinetuneMethod::LoRA),
            "--quantize-nf4 requires -m qlora (not -m lora). Pass -m qlora, \
             or leave the flag out",
        ),
    ];
    for (bad, msg) in checks {
        if bad {
            return refuse(msg);
        }
    }
    Ok(())
}

/// On the default instruct path, NF4 is only enabled when the resolved method is QLoRA.
pub(crate) fn check_instruct_nf4(quantize_nf4: bool, method: Method) -> Result<()> {
    if quantize_nf4 && method != Method::QLoRA {
        return refuse(format!(
            "--quantize-nf4 requires -m qlora (planned method is {method:?}). Pass -m qlora, \
             or leave the flag out"
        ));
    }
    Ok(())
}
