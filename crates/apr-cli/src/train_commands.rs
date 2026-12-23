
/// Training pipeline subcommands (forjar-style plan/apply).
///
/// Thin CLI wrappers around entrenar's training plan/apply infrastructure.
#[derive(Subcommand, Debug)]
pub enum TrainCommands {
    /// Generate a training plan without touching the GPU.
    ///
    /// Validates data quality, checks model compatibility, builds HPO search space,
    /// estimates resource usage, and runs pre-flight checks. Outputs a serializable
    /// plan manifest (text, JSON, or YAML).
    ///
    /// Analogous to `forjar plan` — shows what will happen before committing GPU time.
    Plan {
        /// Path to training data (JSONL). Only read by `apr finetune --task classify`.
        #[arg(long, value_name = "FILE")]
        data: Option<InputFile>,
        /// Model size: "0.5B", "9B", "7B", "13B"
        #[arg(long, default_value = "0.5B")]
        model_size: FreeText,
        /// Path to model weights directory
        #[arg(long, value_name = "DIR")]
        model_path: Option<ModelPath>,
        /// Number of output classes
        #[arg(long, default_value = "5")]
        num_classes: usize,
        /// Task type: pretrain (causal LM). Classification fine-tuning is
        /// `apr finetune --task classify`, not this command.
        #[arg(long, default_value = "pretrain")]
        task: FreeText,
        /// YAML training config (for --task pretrain)
        #[arg(long, value_name = "FILE")]
        config: Option<ConfigPath>,
        /// Output directory for checkpoints
        #[arg(short, long, default_value = "/tmp/training-output")]
        output: OutputPath,
        /// HPO strategy: tpe, grid, random, manual
        #[arg(long, default_value = "tpe")]
        strategy: FreeText,
        /// HPO budget (number of trials)
        #[arg(long, default_value = "20")]
        budget: usize,
        /// Scout mode: 1 epoch per trial for fast exploration
        #[arg(long)]
        scout: bool,
        /// Maximum epochs per trial
        #[arg(long, default_value = "3")]
        max_epochs: usize,
        /// Manual learning rate (only used with --strategy manual)
        #[arg(long)]
        learning_rate: Option<f32>,
        /// Manual LoRA rank (only used with --strategy manual)
        #[arg(long)]
        lora_rank: Option<usize>,
        /// Manual batch size (only used with --strategy manual)
        #[arg(long)]
        batch_size: Option<usize>,
        /// Validation data file (JSONL)
        #[arg(long, value_name = "FILE")]
        val_data: Option<InputFile>,
        /// Test data file (JSONL)
        #[arg(long, value_name = "FILE")]
        test_data: Option<InputFile>,
        /// Output format: text, json, yaml
        #[arg(long, default_value = "text")]
        format: FreeText,
    },

    /// Run causal LM pre-training from a YAML config (`--config <file.yaml>`).
    ///
    /// Loads the training specification from `--config`, applies supported CLI
    /// overrides (`-o`, `--distributed`, `--deterministic`, `--seed`,
    /// `--profile`, `--profile-interval`), and runs training.
    ///
    /// Plan files and HPO/inline plan options are not supported here and are
    /// refused with the YAML key or command to use instead.
    Apply {
        /// [UNSUPPORTED] Plan files are not executed here; use `--config <file.yaml>`
        #[arg(long, value_name = "FILE")]
        plan: Option<ConfigPath>,

        /// YAML training config (required for --task pretrain)
        #[arg(long, value_name = "FILE")]
        config: Option<ConfigPath>,

        /// Task type: pretrain (causal LM). Classification fine-tuning is
        /// `apr finetune --task classify`, not this command.
        #[arg(long, default_value = "pretrain")]
        task: FreeText,

        // ── Refused inline plan params (configure these in --config YAML instead) ──
        /// [UNSUPPORTED] Set `data.train` in `--config <file.yaml>` instead
        #[arg(long, value_name = "FILE")]
        data: Option<InputFile>,
        /// [UNSUPPORTED] Set `model.config` or `model.architecture` in `--config <file.yaml>` instead
        #[arg(long)]
        model_size: Option<FreeText>,
        /// [UNSUPPORTED] Set `model.path` in `--config <file.yaml>` instead
        #[arg(long, value_name = "DIR")]
        model_path: Option<ModelPath>,
        /// [UNSUPPORTED] Causal LM pre-training only; use `apr finetune --task classify`
        #[arg(long)]
        num_classes: Option<usize>,
        /// Output directory for checkpoints.
        ///
        /// When given it OVERRIDES `training.output_dir` in the YAML config.
        /// When omitted, the config's `training.output_dir` is used (default
        /// `./checkpoints`). The directory is created if it does not exist.
        #[arg(short, long, value_name = "DIR")]
        output: Option<OutputPath>,
        /// [UNSUPPORTED] Single-config runner; use `apr train sweep --strategy` instead
        #[arg(long)]
        strategy: Option<FreeText>,
        /// [UNSUPPORTED] Single-config runner; use `apr train sweep --num-configs` instead
        #[arg(long)]
        budget: Option<usize>,
        /// [UNSUPPORTED] Set `training.epochs: 1` in `--config <file.yaml>` instead
        #[arg(long)]
        scout: bool,
        /// [UNSUPPORTED] Set `training.epochs` in `--config <file.yaml>` instead
        #[arg(long)]
        max_epochs: Option<usize>,
        /// [UNSUPPORTED] Set `optimizer.lr` in `--config <file.yaml>` instead
        #[arg(long)]
        learning_rate: Option<f32>,
        /// [UNSUPPORTED] Set `lora.rank` in `--config <file.yaml>` instead
        #[arg(long)]
        lora_rank: Option<usize>,
        /// [UNSUPPORTED] Set `data.batch_size` in `--config <file.yaml>` instead
        #[arg(long)]
        batch_size: Option<usize>,

        // ── Distributed training params (tickets #131-#140, aprender #393) ──
        /// Enable distributed data-parallel training
        #[arg(long)]
        distributed: bool,
        /// Total number of workers (requires --distributed; default: 2)
        #[arg(long, value_name = "N")]
        world_size: Option<usize>,
        /// This worker's global rank (requires --distributed; default: 0 = coordinator)
        #[arg(long, value_name = "N")]
        rank: Option<usize>,
        /// Coordinator address for distributed training (requires --distributed; default: 0.0.0.0:9000)
        #[arg(long, value_name = "HOST:PORT")]
        coordinator_addr: Option<FreeText>,

        // ── Reproducibility params (R-084 C-DETERM-001) ──
        /// Enable bitwise deterministic training (CUBLAS_WORKSPACE_CONFIG, cuDNN deterministic)
        #[arg(long)]
        deterministic: bool,
        /// Random seed for reproducibility (default: from YAML or 42)
        #[arg(long, value_name = "N")]
        seed: Option<u64>,

        // ── Profiling params (PMAT-486) ──
        /// Enable StepProfiler for per-phase wall-clock timing (sets training.profile_interval, default 50)
        #[arg(long)]
        profile: bool,
        /// StepProfiler report interval in steps (sets training.profile_interval in YAML config)
        #[arg(long, value_name = "N")]
        profile_interval: Option<usize>,
    },

    /// Watch a training run with automatic restart on crash and hang detection.
    ///
    /// Monitors a running or to-be-started training process:
    /// - Detects crashes (SIGABRT, SIGSEGV, OOM) and restarts with backoff
    /// - Detects hangs via heartbeat/training_state.json staleness
    /// - Captures GPU state and crash diagnostics
    /// - Auto-enables CUDA_LAUNCH_BLOCKING on async crash pattern
    ///
    /// Sovereign Rust replacement for train-guard.sh.
    Watch {
        /// YAML training config to run and watch
        #[arg(long, value_name = "FILE")]
        config: ConfigPath,

        /// Maximum number of restart attempts
        #[arg(long, default_value = "5")]
        max_restarts: usize,

        /// Heartbeat staleness threshold in seconds
        #[arg(long, default_value = "300")]
        heartbeat_timeout: u64,

        /// Initial backoff delay in seconds
        #[arg(long, default_value = "30")]
        backoff_initial: u64,

        /// Maximum backoff delay in seconds
        #[arg(long, default_value = "600")]
        backoff_max: u64,
    },

    /// Generate hyperparameter sweep configs from a base YAML.
    ///
    /// Creates N training configs with varied hyperparameters using grid
    /// or random search. Each config is a complete YAML that can be
    /// passed to `apr train apply --task pretrain --config <file>`.
    ///
    /// Sovereign Rust replacement for hyperparam-sweep.py.
    Sweep {
        /// Base YAML training config to sweep from
        #[arg(long, value_name = "FILE")]
        config: ConfigPath,

        /// Search strategy: grid or random
        #[arg(long, default_value = "random")]
        strategy: FreeText,

        /// Number of configs to generate (random) or max combinations (grid)
        #[arg(long, default_value = "10")]
        num_configs: usize,

        /// Output directory for generated configs
        #[arg(long, default_value = "sweeps/")]
        output_dir: OutputPath,

        /// Seed for random search reproducibility
        #[arg(long, default_value = "42")]
        seed: u64,
    },

    /// Run successive halving HPO on sweep configs (C-HPO-001).
    ///
    /// Takes a directory of sweep configs (from `apr train sweep`), runs each
    /// for `--steps-per-round` steps, kills the worst half by val_ppl, doubles
    /// steps, and repeats for `--rounds` rounds. Reports the winner with
    /// μTransfer-scaled LR for the target model width.
    ///
    /// References: Hyperband (Li et al. 2018, arXiv:1603.06560),
    /// μTransfer (Yang et al. 2022, arXiv:2203.03466).
    Halving {
        /// Directory containing sweep-*.yaml configs (from `apr train sweep`)
        #[arg(long, value_name = "DIR")]
        sweep_dir: DirPath,

        /// Number of halving rounds (default: 3)
        #[arg(long, default_value = "3")]
        rounds: usize,

        /// Training steps in first round (doubles each round)
        #[arg(long, default_value = "500")]
        steps_per_round: usize,

        /// Proxy model hidden_size (for μTransfer scaling)
        #[arg(long, default_value = "512")]
        source_width: usize,

        /// Target model hidden_size (for μTransfer scaling)
        #[arg(long, default_value = "1024")]
        target_width: usize,

        /// Output JSON file for results
        #[arg(long, default_value = "sweeps/hpo-results.json")]
        output: OutputPath,
    },

    /// Archive a checkpoint into a release bundle.
    ///
    /// Packages model weights, config, training state, and metadata
    /// into a self-contained directory with integrity manifest.
    Archive {
        /// Path to checkpoint directory
        #[arg(value_name = "CHECKPOINT_DIR")]
        checkpoint_dir: ModelPath,

        /// Output archive directory
        #[arg(short, long, value_name = "DIR")]
        output: OutputPath,

        /// Release version tag (e.g., "v1.0")
        #[arg(long = "release-version")]
        release_version: Option<FreeText>,

        /// Release notes
        #[arg(long)]
        notes: Option<FreeText>,
    },

    /// Submit multi-adapter training jobs to a cluster (GPU-SHARE Phase 3).
    ///
    /// Reads a cluster.yaml config, places adapter jobs across nodes using
    /// the greedy placement algorithm, and generates launch commands.
    Submit {
        /// Path to cluster config YAML
        #[arg(long, value_name = "FILE")]
        cluster: ConfigPath,

        /// Model checkpoint path (.apr)
        #[arg(long, value_name = "FILE")]
        model: ModelPath,

        /// Adapter specs: DATA:CHECKPOINT pairs (one per adapter)
        #[arg(long = "adapter", value_name = "DATA:CHECKPOINT")]
        adapters: Vec<FreeText>,

        /// LoRA rank
        #[arg(long, default_value = "16")]
        rank: u32,

        /// Number of training epochs
        #[arg(long, default_value = "3")]
        epochs: u32,

        /// Estimated VRAM budget per adapter (MB)
        #[arg(long, default_value = "6000")]
        budget_mb: u64,

        /// Dry run: show placement and commands without executing
        #[arg(long)]
        dry_run: bool,
    },

    /// Show cluster status: nodes, GPUs, adapter capacity (GPU-SHARE Phase 3).
    ///
    /// Reads a cluster.yaml config and displays node health, VRAM availability,
    /// and adapter placement capacity.
    ClusterStatus {
        /// Path to cluster config YAML
        #[arg(long, value_name = "FILE")]
        cluster: ConfigPath,
    },
}
