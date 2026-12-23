<!-- PCU: getting-started-first-training | contract: contracts/apr-page-getting-started-first-training-v1.yaml -->
<!-- Example: cargo run -p aprender-core --example none -->
<!-- Status: enforced -->

# First Training

Fine-tune a model with LoRA:

```bash
# Fine-tune with LoRA adapter
apr finetune model.gguf \
  --adapter lora \
  --rank 64 \
  --data train.jsonl \
  --output adapter.safetensors

# Apply the adapter
apr finetune --merge model.apr --adapter adapter.safetensors -o fine-tuned.apr
```

## Training Pipeline

For full training workflows:

```bash
# Plan (dry-run, shows what will happen)
apr train plan config.yaml

# Execute
apr train apply config.yaml

# Monitor in real-time
apr monitor
```

## Knowledge Distillation

```bash
# The teacher writes training text (config with `synthetic_data`);
# then train the student on it with `apr finetune`.
apr distill --config distill.yaml --stage generate
```
