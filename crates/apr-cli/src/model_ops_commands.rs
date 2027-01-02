/// The flags `apr finetune --recipe` refuses, because the recipe carries their value
/// (CRUX-001). clap ignores defaults here: only a flag the user typed conflicts.
/// Two values the recipe may carry are NOT here: `--model-size` and `--output` are accepted
/// and win over `model_size` and `output.dir` (finetune.rs `recipe_overrides` records it).
#[cfg(feature = "training")]
pub(crate) const FINETUNE_RECIPE_CARRIES: [&str; 31] = [
    "file",
    "method",
    "preset",
    "init_recipe",
    "heldout",
    "auto_split",
    "seed",
    "force",
    "lora_plus_ratio",
    "neftune_alpha",
    "loftq_bits",
    "rank",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "data",
    "adapter",
    "merge",
    "epochs",
    "learning_rate",
    "task",
    "num_classes",
    "oversample",
    "max_seq_len",
    "adapters",
    "adapters_config",
    "role",
    "bind",
    "coordinator",
    "expect_workers",
    "quantize_nf4",
];

#[derive(Subcommand, Debug, Clone)]
pub enum DistillAction {
    /// Extract teacher completions into an ordinal-sorted JSONL corpus with resume and SPDX receipt
    Extract(crate::commands::distill_extract::DistillExtractArgs),
}

#[derive(Subcommand, Debug)]
pub enum ModelOpsCommands {
    /// Fine-tune model with LoRA/QLoRA (GH-244)
    #[cfg(feature = "training")]
    Finetune {
        /// Input model file
        #[arg(value_name = "FILE")]
        file: Option<ModelPath>,
        /// Named verified dense preset (e.g. qwen2.5-coder-7b, qwen3-1.5b, llama3.1-8b)
        #[arg(long, value_name = "NAME")]
        preset: Option<FreeText>,
        /// Scaffold a materialized, validated apr-recipe-v1 YAML at this path (requires --preset, --data, and either --heldout or --auto-split)
        #[arg(long, value_name = "FILE")]
        init_recipe: Option<OutputPath>,
        /// Held-out eval JSONL file for --init-recipe
        #[arg(long, value_name = "FILE")]
        heldout: Option<InputFile>,
        /// Deterministically carve a duplicate-grouped heldout fraction in (0.0, 0.5) for --init-recipe
        #[arg(long, value_name = "FRAC")]
        auto_split: Option<f64>,
        /// Deterministic RNG seed for --init-recipe (default: 42)
        #[arg(long, default_value = "42")]
        seed: u64,
        /// Allow --init-recipe to overwrite existing output files (never overwrites input)
        #[arg(long)]
        force: bool,
        /// Opt-in LoRA+ differential B/A learning-rate ratio (must be finite and > 0)
        #[arg(long, value_name = "RATIO")]
        lora_plus_ratio: Option<f64>,
        /// Opt-in NEFTune embedding noise alpha (must be finite and >= 0)
        #[arg(long, value_name = "ALPHA")]
        neftune_alpha: Option<f64>,
        /// Opt-in LoftQ quantization-aware LoRA init bit-width (2..=8)
        #[arg(long, value_name = "BITS")]
        loftq_bits: Option<u8>,
        /// Fine-tuning method: auto, full, lora, qlora
        #[arg(long, short = 'm', default_value = "auto")]
        method: FreeText,
        /// LoRA rank (default: auto-selected)
        #[arg(long, short = 'r')]
        rank: Option<u32>,
        /// LoRA alpha (scaling numerator). Must be positive. Default: the planner's alpha (2 x rank).
        #[arg(long, value_name = "ALPHA")]
        lora_alpha: Option<f32>,
        /// LoRA dropout probability in [0.0, 1.0) (default: 0.0)
        #[arg(long, value_name = "DROPOUT")]
        lora_dropout: Option<f32>,
        /// LoRA target modules (comma-separated, e.g. `q_proj,v_proj` or `all-linear`; default: `q_proj,v_proj`)
        #[arg(long, value_name = "MODULES")]
        target_modules: Option<FreeText>,
        /// Available VRAM in GB (default: 16.0 when `--preset` is omitted)
        #[arg(long)]
        vram: Option<f64>,
        /// Plan mode (estimate only); `--dry-run` is the same flag
        #[arg(long, alias = "dry-run")]
        plan: bool,
        /// Training data file (JSONL format)
        #[arg(long, short = 'd', value_name = "FILE")]
        data: Option<InputFile>,
        /// Output path (adapter dir or merged model)
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Adapter path for merge mode
        #[arg(long)]
        adapter: Option<InputFile>,
        /// Merge adapter into base model
        #[arg(long)]
        merge: bool,
        /// Training epochs (default: 3 when `--preset` is omitted)
        #[arg(long)]
        epochs: Option<u32>,
        /// Learning rate. Default is rank-aware: the classic 2e-4 diverges at
        /// the high LoRA ranks auto-selected to fill VRAM (e.g. rank 256), so
        /// when omitted the recommendation is auto-lowered (2e-4 at rank<=32
        /// down to ~2.5e-5 at rank 256). Pass an explicit value to override.
        #[arg(long)]
        learning_rate: Option<f64>,
        /// Model size for planning (e.g., "7B", "1.5B")
        #[arg(long, value_name = "SIZE")]
        model_size: Option<FreeText>,
        /// Fine-tuning task: classify (sequence classification)
        #[arg(long)]
        task: Option<FreeText>,
        /// Number of classes for classification task
        #[arg(long, default_value = "5")]
        num_classes: usize,
        /// Checkpoint format(s) the training run writes: auto (what the training path writes: safetensors for LoRA/QLoRA, apr,safetensors for --task classify) or a comma-separated list of apr, safetensors. A format the path does not write is refused.
        #[arg(long, value_name = "FORMAT", default_value = "auto")]
        checkpoint_format: FreeText,
        /// Oversample minority classes to match majority (for imbalanced datasets)
        #[arg(long)]
        oversample: bool,
        /// Maximum sequence length for GPU buffer allocation (lower = less VRAM)
        #[arg(long, value_name = "LEN")]
        max_seq_len: Option<usize>,
        /// Quantize frozen weights to NF4 (4-bit) for QLoRA training (~8x VRAM savings)
        #[arg(long)]
        quantize_nf4: bool,
        /// Run Qwen4 fused CUDA NF4+LoRA training path (Q4-QLORA-06)
        #[arg(long)]
        qlora: bool,
        /// Number of fused QLoRA optimizer steps (used with --qlora)
        #[arg(long, value_name = "N")]
        steps: Option<u32>,
        /// GPU indices for data-parallel training (e.g., "0,1" for dual GPU)
        #[arg(long, value_name = "INDICES")]
        gpus: Option<FreeText>,
        /// GPU backend selection: auto, cuda, wgpu
        // #2583: no `value_parser` here meant `--gpu-backend cudaa` parsed and
        // silently took the `_ =>` ("auto") arm of `gpu_backend_notice`.
        #[arg(long, value_name = "BACKEND", value_parser = FINETUNE_GPU_BACKEND_VALUES)]
        #[arg(default_value = "auto")]
        gpu_backend: String,
        /// Distributed training role: coordinator or worker
        #[arg(long, value_name = "ROLE")]
        role: Option<FreeText>,
        /// Address to bind (coordinator) or connect to (worker)
        #[arg(long, value_name = "ADDR")]
        bind: Option<FreeText>,
        /// Coordinator address for worker nodes (e.g., "intel:9000")
        #[arg(long, value_name = "ADDR")]
        coordinator: Option<FreeText>,
        /// Expected number of workers (coordinator only)
        #[arg(long, value_name = "N")]
        expect_workers: Option<usize>,
        /// Wait for VRAM availability before training (timeout in seconds, 0 = no wait)
        #[arg(long, value_name = "SECS", default_value = "0")]
        wait_gpu: u64,
        /// Multi-adapter training: data:checkpoint pairs (GPU-SHARE Phase 2)
        /// Format: --adapters data/corpus-a.jsonl:checkpoints/adapter-a
        /// Can be specified multiple times for concurrent adapter training.
        #[arg(long, value_name = "DATA:CHECKPOINT")]
        adapters: Vec<FreeText>,

        /// Multi-adapter config file: TOML with [[adapter]] entries (GPU-SHARE §2.4)
        #[arg(long, value_name = "FILE")]
        adapters_config: Option<ConfigPath>,

        /// Enable experimental CUDA MPS for concurrent GPU sharing (GPU-SHARE §1.5).
        /// WARNING: A GPU fault in any MPS client will crash ALL clients on that GPU.
        #[arg(long)]
        experimental_mps: bool,

        /// MPS thread percentage (1-100). Controls SM allocation per process.
        /// Only effective with --experimental-mps. Default: 50.
        #[arg(long, value_name = "PCT", default_value = "50")]
        gpu_share: u32,

        /// PMAT-486: Enable StepProfiler for per-phase wall-clock timing
        #[arg(long)]
        profile: bool,

        /// Declarative recipe (contracts/apr-recipe-v1.yaml): base, data, method, eval and seed
        /// in one file. It is validated before any model is loaded, and the flags whose value
        /// it carries are refused beside it. --model-size and --output still apply: each wins
        /// over the recipe's model_size and output.dir, and the run prints the replacement
        #[arg(long, value_name = "FILE", conflicts_with_all = FINETUNE_RECIPE_CARRIES)]
        recipe: Option<ConfigPath>,
    },
    /// Prune model (structured/unstructured pruning) (GH-247)
    Prune {
        /// Input model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Pruning method: magnitude, structured, depth, width, wanda, sparsegpt
        #[arg(long, short = 'm', default_value = "magnitude")]
        method: FreeText,
        /// Target pruning ratio (0-1)
        #[arg(long, default_value = "0.5")]
        target_ratio: f32,
        /// Sparsity level (0-1)
        #[arg(long, default_value = "0.0")]
        sparsity: f32,
        /// Output file path
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Layers to remove for depth pruning (e.g., "20-24")
        #[arg(long)]
        remove_layers: Option<FreeText>,
        /// Analyze mode (identify pruning opportunities)
        #[arg(long)]
        analyze: bool,
        /// Plan mode (estimate only)
        #[arg(long)]
        plan: bool,
        /// Calibration data file
        #[arg(long, value_name = "FILE")]
        calibration: Option<InputFile>,
    },
    /// Knowledge distillation (teacher -> student) (GH-247, ALB-011)
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Distill {
        /// Optional distill subcommand (e.g. `extract`)
        #[command(subcommand)]
        action: Option<DistillAction>,
        /// Teacher model file (positional, for file-based mode)
        #[arg(value_name = "TEACHER")]
        teacher: Option<ModelPath>,
        /// Student model file
        #[arg(long, value_name = "FILE")]
        student: Option<ModelPath>,
        /// Training data file
        #[arg(long, short = 'd', value_name = "FILE")]
        data: Option<InputFile>,
        /// Output file path
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Distillation strategy: standard, progressive, ensemble
        #[arg(long, default_value = "standard")]
        strategy: FreeText,
        /// Temperature for softmax scaling
        #[arg(long, default_value = "3.0")]
        temperature: f64,
        /// Alpha weight for KL vs task loss
        #[arg(long, default_value = "0.7")]
        alpha: f64,
        /// Training epochs
        #[arg(long, default_value = "3")]
        epochs: u32,
        /// Plan mode (estimate only)
        #[arg(long)]
        plan: bool,
        /// YAML config file for two-stage distillation (ALB-011)
        #[arg(long, value_name = "FILE")]
        config: Option<ConfigPath>,
        /// Distillation stage: precompute, train (logit KD), or generate (text-based, GH-455)
        #[arg(long, value_name = "STAGE")]
        stage: Option<FreeText>,
        /// SPEC-DISTILL-001 Phase 3-prep (PMAT-697): teacher/student backend
        /// selector. `fixture` (default) uses the in-memory FixtureTeacher
        /// + FixtureStudent (CPU-only, useful for plumbing tests + CI).
        /// `cuda` constructs CudaTrainerTeacher + CudaStudentProvider from
        /// the on-disk teacher / student checkpoints — required for the
        /// real F-DISTILL-SMOKE-001 falsifier on GPU hardware.
        // The runtime check in `distill::run()` already rejects an unknown value
        // by name; this makes `--help` advertise the set too (#2583 follow-up).
        #[arg(long, value_name = "BACKEND", value_parser = DISTILL_BACKEND_VALUES)]
        #[arg(default_value = "fixture")]
        backend: String,
        /// SPEC-DISTILL-001 Phase 4 Stage B-2: real-corpus training data.
        /// Path to a directory containing `.bin` token shards (u32 LE,
        /// matching the format `apr tokenize encode-corpus` produces).
        /// When set, the distillation pipeline reads batches from this
        /// directory via `ShardBatchSource`. When unset (the default),
        /// the pipeline uses `SyntheticBatchSource` (identity-mapping
        /// smoke; see PMAT-698m / PMAT-698o).
        ///
        /// Phase 4 50K-step dispatch sets this to a tokenized Python
        /// corpus directory.
        #[arg(long, value_name = "DIR")]
        dataset: Option<InputFile>,
    },
    /// Deterministic contextual bandit policy for kernel/inference RL (APR-LEARN-001)
    Learn(crate::commands::learn::LearnArgs),
}

#[cfg(all(test, feature = "training"))]
mod lora_alpha_parse_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Harness {
        #[command(subcommand)]
        cmd: ModelOpsCommands,
    }

    fn finetune_lora_alpha(args: &[&str]) -> Result<Option<f32>, clap::Error> {
        let mut argv = vec!["harness", "finetune"];
        argv.extend_from_slice(args);
        let parsed = Harness::try_parse_from(argv)?;
        match parsed.cmd {
            ModelOpsCommands::Finetune { lora_alpha, .. } => Ok(lora_alpha),
            other => panic!("expected Finetune, got {other:?}"),
        }
    }

    #[test]
    fn lora_alpha_flag_parses_to_its_value() {
        let got = finetune_lora_alpha(&["--lora-alpha", "8"]).expect("flag must parse");
        assert_eq!(got, Some(8.0));
    }

    #[test]
    fn lora_alpha_absent_is_none() {
        let got = finetune_lora_alpha(&[]).expect("no flag must parse");
        assert_eq!(got, None);
    }

    #[test]
    fn lora_alpha_conflicts_with_recipe() {
        let err = finetune_lora_alpha(&["--recipe", "recipe.yaml", "--lora-alpha", "8"])
            .expect_err("--recipe must refuse --lora-alpha");
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn lora_alpha_is_listed_as_a_recipe_carried_flag() {
        assert!(FINETUNE_RECIPE_CARRIES.contains(&"lora_alpha"));
    }
}

#[cfg(all(test, feature = "training"))]
mod target_modules_parse_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Harness {
        #[command(subcommand)]
        cmd: ModelOpsCommands,
    }

    fn parse_tm(args: &[&str]) -> Result<Option<String>, clap::Error> {
        let mut argv = vec!["harness", "finetune"];
        argv.extend_from_slice(args);
        match Harness::try_parse_from(argv)?.cmd {
            ModelOpsCommands::Finetune { target_modules, .. } => {
                Ok(target_modules.map(|t| t.as_str().to_string()))
            }
            other => panic!("expected Finetune, got {other:?}"),
        }
    }

    #[test]
    fn target_modules_cli_parses_defaults_and_conflicts_with_recipe() {
        assert_eq!(
            parse_tm(&["--target-modules", "q_proj,v_proj"])
                .unwrap()
                .as_deref(),
            Some("q_proj,v_proj")
        );
        assert_eq!(parse_tm(&[]).unwrap(), None);
        let err =
            parse_tm(&["--recipe", "r.yaml", "--target-modules", "q_proj,v_proj"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
        assert!(FINETUNE_RECIPE_CARRIES.contains(&"target_modules"));
    }
}
