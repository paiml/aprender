/// Sovereign Hugging Face publishing subcommands (`APR-PUBLISH-001`)
#[derive(Subcommand, Debug)]
pub enum PublishSovereignCommands {
    /// Offline pre-flight verification of provenance manifest and README parity (`PV-PUB-001`..`005`)
    Check {
        /// Release bundle directory containing `provenance.receipt.json`
        #[arg(long, value_name = "DIR")]
        dir: DirPath,
        /// Optional contract filter (e.g., `PV-PUB-001`)
        #[arg(long, value_name = "CONTRACT")]
        contract: Option<FreeText>,
    },
    /// Deterministically render Hugging Face `README.md` from verified receipts (`PV-PUB-002`)
    Card {
        /// Release bundle directory containing `provenance.receipt.json`
        #[arg(long, value_name = "DIR")]
        dir: DirPath,
        /// Output path for generated `README.md`
        #[arg(long, value_name = "README")]
        out: OutputPath,
    },
    /// Push tri-format bundle to Hugging Face Hub (defaults to offline dry-run)
    Push {
        /// Release bundle directory containing `provenance.receipt.json`
        #[arg(long, value_name = "DIR")]
        dir: DirPath,
        /// Target Hugging Face repository ID (`org/repo`)
        #[arg(long, value_name = "REPO")]
        repo: FreeText,
        /// Immutable release tag (e.g., `v0.85.0`)
        #[arg(long, value_name = "TAG")]
        tag: FreeText,
        /// Explicitly allow network egress (requires `HF_TOKEN`)
        #[arg(long)]
        allow_network: bool,
    },
    /// Validate and publish Parquet dataset repository (zero `.py` loaders, `PV-PUB-005`)
    Dataset {
        /// Dataset directory containing Parquet shards and `provenance.receipt.json`
        #[arg(long, value_name = "DIR")]
        dir: DirPath,
        /// Target Hugging Face dataset repository ID (`org/repo`)
        #[arg(long, value_name = "REPO")]
        repo: FreeText,
        /// Immutable release tag (e.g., `v0.85.0`)
        #[arg(long, value_name = "TAG")]
        tag: FreeText,
        /// Explicitly allow network egress (requires `HF_TOKEN`)
        #[arg(long)]
        allow_network: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum ToolCommands {
    /// Qwen2.5-Coder showcase demo
    Showcase {
        /// Run all steps with auto-verification
        #[arg(long)]
        auto_verify: bool,
        /// Run specific step
        #[arg(long)]
        step: Option<FreeText>,
        /// Model tier: tiny (0.5B), small (1.5B), medium (7B), large (32B)
        #[arg(long, default_value = "small")]
        tier: FreeText,
        /// Model directory
        #[arg(long, default_value = "./models")]
        model_dir: DirPath,
        /// Baselines to compare: llama-cpp,ollama
        #[arg(long, default_value = "llama-cpp,ollama")]
        baseline: FreeText,
        /// Enable ZRAM compression
        #[arg(long)]
        zram: bool,
        /// Number of benchmark runs (spec: minimum 30)
        #[arg(long, default_value = "30")]
        runs: usize,
        /// Force GPU acceleration
        #[arg(long)]
        gpu: bool,
        /// Output results as JSON
        #[arg(long)]
        json: bool,
        /// Verbose output
        #[arg(short, long)]
        verbose: bool,
        /// Quiet mode (errors only)
        #[arg(short, long)]
        quiet: bool,
    },
    /// Rosetta Stone - Universal model format converter (PMAT-ROSETTA-001)
    Rosetta {
        #[command(subcommand)]
        action: RosettaCommands,
    },
    /// Publish model to HuggingFace Hub (APR-PUB-001 / APR-PUBLISH-001)
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Publish {
        /// Sovereign publishing subcommand (`check`, `card`, `push`, `dataset`)
        #[command(subcommand)]
        action: Option<PublishSovereignCommands>,
        /// Directory containing model files to publish
        #[arg(value_name = "DIRECTORY", required = true)]
        directory: Option<DirPath>,
        /// HuggingFace repository ID (e.g., paiml/whisper-apr-tiny)
        #[arg(value_name = "REPO_ID", required = true)]
        repo_id: Option<FreeText>,
        /// Model display name
        #[arg(long)]
        model_name: Option<FreeText>,
        /// License (SPDX identifier, default: mit)
        #[arg(long, default_value = "mit")]
        license: FreeText,
        /// Pipeline tag (e.g., automatic-speech-recognition, text-generation)
        #[arg(long, default_value = "text-generation")]
        pipeline_tag: FreeText,
        /// Library name (e.g., whisper-apr, aprender)
        #[arg(long)]
        library_name: Option<FreeText>,
        /// Additional tags (comma-separated)
        #[arg(long, value_delimiter = ',')]
        tags: Option<Vec<FreeText>>,
        /// Commit message
        #[arg(long)]
        message: Option<FreeText>,
        /// Dry run (preview without uploading)
        #[arg(long)]
        dry_run: bool,
        /// Plan mode (alias for --dry-run)
        #[arg(long)]
        plan: bool,
    },
    /// Model Oracle: identify family, size, constraints, and contract compliance
    ///
    /// Three modes:
    ///   apr oracle <FILE>         - Analyze local model file
    ///   apr oracle hf://org/repo  - Query HuggingFace API
    ///   apr oracle --family qwen2 - Describe contract from YAML
    Oracle {
        /// Model file path or hf:// URI
        #[arg(value_name = "SOURCE")]
        source: Option<ModelRef>,
        /// Show contract for a model family (e.g., qwen2, llama, whisper, bert)
        #[arg(long)]
        family: Option<FreeText>,
        /// Filter to a specific size variant (e.g., 0.5b, 7b)
        #[arg(long)]
        size: Option<FreeText>,
        /// Run full contract compliance check
        #[arg(long)]
        compliance: bool,
        /// List all tensor shapes
        #[arg(long)]
        tensors: bool,
        /// Show statistical analysis (GQA, memory, FFN, FLOPS)
        #[arg(long)]
        stats: bool,
        /// Show architecture explanations with literature references
        #[arg(long)]
        explain: bool,
        /// Show kernel compatibility report (quantization, TPS estimates)
        #[arg(long)]
        kernels: bool,
        /// Cross-validate contract against HuggingFace config.json
        #[arg(long)]
        validate: bool,
        /// Enable all analysis sections (stats + explain + kernels + validate)
        #[arg(long)]
        full: bool,
    },

    /// Encrypt model weights at rest using BLAKE3-derived keystream + MAC.
    ///
    /// Produces an encrypted `.enc` file with integrity verification.
    /// Key derivation uses BLAKE3 derive_key from a passphrase or key file.
    Encrypt {
        /// Path to model file (safetensors, GGUF, etc.)
        #[arg(value_name = "FILE")]
        file: InputFile,

        /// Output path for encrypted file
        #[arg(short, long, value_name = "FILE")]
        output: OutputPath,

        /// Encryption key file (32 bytes). If omitted, reads passphrase from stdin.
        #[arg(long, value_name = "FILE")]
        key_file: Option<ConfigPath>,

        /// Force overwrite if output file exists
        #[arg(long)]
        force: bool,
    },

    /// Decrypt model weights encrypted with `apr encrypt`.
    Decrypt {
        /// Path to encrypted `.enc` file
        #[arg(value_name = "FILE")]
        file: InputFile,

        /// Output path for decrypted model
        #[arg(short, long, value_name = "FILE")]
        output: OutputPath,

        /// Decryption key file (32 bytes). If omitted, reads passphrase from stdin.
        #[arg(long, value_name = "FILE")]
        key_file: Option<ConfigPath>,

        /// Force overwrite if output file exists
        #[arg(long)]
        force: bool,
    },
}
