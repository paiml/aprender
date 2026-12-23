<!-- PCU: cli-reference-apr-finetune | contract: contracts/apr-page-cli-reference-apr-finetune-v1.yaml -->
<!-- Example: cargo run -p aprender-core --example none -->
<!-- Status: enforced -->

# apr finetune

```
Fine-tune model with LoRA/QLoRA (GH-244)

Usage: apr finetune [OPTIONS] [FILE]

Arguments:
  [FILE]  Input model file

Options:
  -m, --method <METHOD>                Fine-tuning method: auto, lora, qlora (auto never picks full; full is refused: only LoRA adapters are trained) [default: auto]
  -r, --rank <RANK>                    LoRA rank (default: auto-selected)
      --lora-alpha <ALPHA>             LoRA alpha (scaling numerator). Must be positive. Default: the planner's alpha; with --task classify, the rank
      --lora-dropout <DROPOUT>         LoRA dropout probability in [0.0, 1.0) (default: 0.0)
      --target-modules <MODULES>       LoRA target modules (comma-separated, e.g. `q_proj,v_proj` or `all-linear`; default: `q_proj,v_proj`; --task classify adapts q_proj,v_proj only)
      --vram <VRAM>                    Available VRAM in GB [default: 16.0]
      --plan                           Plan mode (estimate only); `--dry-run` is the same flag
  -d, --data <FILE>                    Training data file (JSONL format)
  -o, --output <OUTPUT>                Output path (adapter dir or merged model)
      --adapter <ADAPTER>              Adapter path for merge mode (requires --merge)
      --merge                          Merge adapter into base model (incompatible with training flags)
      --epochs <EPOCHS>                Training epochs [default: 3]
      --learning-rate <LEARNING_RATE>  Learning rate (default: rank-aware, auto-lowered at high ranks)
      --model-size <SIZE>              Model size for planning (e.g., "7B", "1.5B")
      --task <TASK>                    Fine-tuning task: classify (sequence classification; omit for LoRA/QLoRA instruction fine-tuning)
      --num-classes <NUM_CLASSES>      With --task classify: number of classes (>= 2) [default: 5]
      --checkpoint-format <FORMAT>     Checkpoint format(s) the training run writes: auto (what
                                       the training path writes: safetensors for LoRA/QLoRA,
                                       apr,safetensors for --task classify) or a comma-separated
                                       list of apr, safetensors. A format the path does not write is
                                       refused [default: auto]
      --oversample                     With --task classify: oversample minority classes to match majority (for imbalanced datasets)
      --max-seq-len <LEN>              Maximum sequence length for GPU buffer allocation (lower = less VRAM)
      --quantize-nf4                   Quantize frozen weights to NF4 (4-bit) for QLoRA training (~8x VRAM savings; requires -m qlora, not available with --task classify)
      --qlora                          Run Qwen4 fused CUDA NF4+LoRA training path (Q4-QLORA-06)
      --steps <N>                      Number of fused QLoRA optimizer steps (used with --qlora)
      --gpus <INDICES>                 GPU indices for data-parallel training (e.g., "0,1" for dual GPU)
      --gpu-backend <BACKEND>          GPU backend selection: auto, cuda, wgpu [default: auto]
      --role <ROLE>                    Distributed training role: coordinator or worker
      --bind <ADDR>                    Address to bind (coordinator) or connect to (worker)
      --coordinator <ADDR>             Coordinator address for worker nodes (e.g., "intel:9000")
      --expect-workers <N>             Expected number of workers (coordinator only)
      --wait-gpu <SECS>                Wait for VRAM availability before training (timeout in
                                       seconds, 0 = no wait) [default: 0]
      --adapters <DATA:CHECKPOINT>     Multi-adapter training: data:checkpoint pairs (GPU-SHARE
                                       Phase 2) Format: --adapters
                                       data/corpus-a.jsonl:checkpoints/adapter-a Can be specified
                                       multiple times for concurrent adapter training
      --adapters-config <FILE>         Multi-adapter config file: TOML with [[adapter]] entries
                                       (GPU-SHARE §2.4)
      --experimental-mps               Enable experimental CUDA MPS for concurrent GPU sharing
                                       (GPU-SHARE §1.5). WARNING: A GPU fault in any MPS client will
                                       crash ALL clients on that GPU
      --gpu-share <PCT>                MPS thread percentage (1-100). Controls SM allocation per
                                       process. Only effective with --experimental-mps. Default: 50
                                       [default: 50]
      --profile                        PMAT-486: Enable StepProfiler for per-phase wall-clock timing
      --recipe <FILE>                  Declarative recipe (contracts/apr-recipe-v1.yaml): base,
                                       data, method, eval and seed in one file. It is validated
                                       before any model is loaded, and the flags whose value it
                                       carries are refused beside it. --model-size and --output
                                       still apply: each wins over the recipe's model_size and
                                       output.dir, and the run prints the replacement
      --json                           Output as JSON
  -v, --verbose                        Verbose output
  -q, --quiet                          Quiet mode (errors only)
      --offline                        Disable network access (Sovereign AI compliance, Section 9)
      --skip-contract                  Skip tensor contract validation (PMAT-237: use with
                                       diagnostic tooling)
  -h, --help                           Print help
  -V, --version                        Print version
```
