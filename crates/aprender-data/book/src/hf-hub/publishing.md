# Publishing to HuggingFace Hub

alimentar is the **only Rust crate** with native HuggingFace Hub upload support. The official `hf-hub` crate only supports downloads.

## Critical Warning: Data Quality Before Publishing

> **WARNING: Publishing low-quality datasets to HuggingFace is HARMFUL to the ML community.**
>
> Poor quality training data leads to:
> - Models that learn incorrect patterns
> - Wasted compute resources on garbage training
> - Propagation of errors across downstream models
> - Reduced trust in the dataset ecosystem
>
> **ALWAYS validate your data quality before publishing.**

## Data Quality Checklist

Before uploading ANY dataset to HuggingFace, verify:

### 1. Run Quality Score

```bash
# Check quality score - MINIMUM Grade B (85%) required
aprender-data quality score my_dataset.parquet

# Example output:
# Quality Score: 92.3% (Grade A)
# - Completeness: 98% (no null values in critical columns)
# - Uniqueness: 95% (low duplicate rate)
# - Consistency: 89% (format validation passed)
# - Schema: 100% (all types valid)
```

### 2. Quality Grade Requirements

| Grade | Score | Recommendation |
|-------|-------|----------------|
| A | 95%+ | Excellent - safe to publish |
| B | 85-94% | Good - review warnings before publishing |
| C | 70-84% | **DO NOT PUBLISH** - fix issues first |
| D | <70% | **REJECTED** - major quality problems |

### 3. Use Quality Profiles

```bash
# Apply domain-specific quality rules
aprender-data quality score --profile ml-training data.parquet
aprender-data quality score --profile doctest-corpus doctests.parquet
aprender-data quality score --profile code-translation code.parquet
```

## Improving Data Quality

### Recipe 1: Clean with `aprender-data`

[`aprender-data`](https://github.com/paiml/aprender) provides built-in deduplication and text-quality filtering:

```bash
# Install aprender-data CLI
cargo install aprender-data --features cli

# Deduplicate and filter low-quality text rows
aprender-data dedup input.parquet --output deduped.parquet
aprender-data filter-text deduped.parquet --output cleaned.parquet

# Verify improvement
aprender-data quality score cleaned.parquet
```

### Recipe 2: Balance and Split Training Data with `apr`

Training pipelines use `aprender-train` (library crate `entrenar`, which does not ship a standalone `entrenar` binary). CLI data preparation and training workflows live in `apr` (`apr-cli`):

```bash
# Install the apr CLI
cargo install apr-cli

# Audit, balance classes, and split JSONL training data
apr data audit train.jsonl
apr data balance train.jsonl --strategy oversample --output balanced.jsonl
apr data split balanced.jsonl --output ./splits

# Verify quality maintained
aprender-data quality score balanced.jsonl
```

### Recipe 3: Full Pipeline

```bash
#!/bin/bash
# quality_pipeline.sh - MANDATORY before HF Hub publishing

set -e  # Exit on any error

INPUT="$1"
OUTPUT="$2"
REPO="$3"

echo "=== Step 1: Initial Quality Check ==="
INITIAL=$(aprender-data quality score "$INPUT" --json | jq '.score')
echo "Initial quality: $INITIAL%"

if (( $(echo "$INITIAL < 70" | bc -l) )); then
    echo "ERROR: Initial quality too low. Cleaning required."

    echo "=== Step 2: Clean with aprender-data ==="
    aprender-data dedup "$INPUT" --output /tmp/deduped.parquet
    aprender-data filter-text /tmp/deduped.parquet --output /tmp/cleaned.parquet

    echo "=== Step 3: Validate cleaning ==="
    CLEANED=$(aprender-data quality score /tmp/cleaned.parquet --json | jq '.score')
    echo "After cleaning: $CLEANED%"

    INPUT="/tmp/cleaned.parquet"
fi

echo "=== Step 4: Final Quality Gate ==="
FINAL=$(aprender-data quality score "$INPUT" --json | jq '.score')

if (( $(echo "$FINAL < 85" | bc -l) )); then
    echo "FATAL: Quality score $FINAL% below 85% threshold"
    echo "DO NOT PUBLISH - fix data quality issues first"
    exit 1
fi

echo "=== Step 5: Publish to HuggingFace ==="
aprender-data hub push "$INPUT" "$REPO" \
    --readme /tmp/readme.md \
    --message "Quality-validated upload (score: $FINAL%)"

echo "SUCCESS: Published with quality score $FINAL%"
```

## CLI Usage

### Basic Upload

```bash
# Set your HuggingFace token
export HF_TOKEN="hf_xxxxx"

# Upload parquet file
aprender-data hub push data.parquet paiml/my-dataset

# Upload with custom path
aprender-data hub push train.parquet paiml/my-dataset \
    --path-in-repo data/train.parquet

# Upload with README
aprender-data hub push data.parquet paiml/my-dataset \
    --readme README.md \
    --message "Initial upload with doctest corpus"
```

### With Quality Enforcement

```bash
# Recommended: Check quality before publishing
aprender-data quality score data.parquet && \
aprender-data hub push data.parquet paiml/my-dataset
```

## API Usage

```rust
use alimentar::hf_hub::HfPublisher;

// Create publisher
let publisher = HfPublisher::new("paiml/my-dataset")
    .with_token(std::env::var("HF_TOKEN").unwrap())
    .with_commit_message("Upload quality-validated corpus");

// Upload parquet (uses LFS for binary files)
publisher.upload_parquet_file_sync(
    Path::new("data.parquet"),
    "data/train.parquet"
)?;

// Upload README (validates dataset card)
publisher.upload_readme_validated_sync(&readme_content)?;
```

## Technical Details

### File Type Detection

| File Type | Method | API |
|-----------|--------|-----|
| Text (.md, .json, .csv) | Direct NDJSON | `/api/datasets/{repo}/commit/main` |
| Binary (.parquet, .arrow, .png) | LFS Batch | `/datasets/{repo}.git/info/lfs/objects/batch` |

### LFS Upload Flow

1. Compute SHA256 hash of file content
2. POST to LFS batch API with object OID
3. Extract presigned S3 URL from response
4. PUT binary content to S3
5. POST NDJSON commit with `lfsFile` reference

## Common Issues

### "Quality score below threshold"

```
ERROR: Quality score 72% below 85% threshold

Fix: Run aprender-data / apr data commands to address issues:
  - Remove duplicates: aprender-data dedup input.parquet -o deduped.parquet
  - Filter low-quality text: aprender-data filter-text deduped.parquet -o cleaned.parquet
  - Audit & balance JSONL classes: apr data audit train.jsonl && apr data balance train.jsonl -o balanced.jsonl
```

### "Invalid task_categories"

```
ERROR: Invalid 'task_categories': 'text2text-generation' is not valid

Fix: Use valid HuggingFace task category:
  - text-generation
  - translation
  - text-classification
```

See [Dataset Card Validation](./api-reference.md#dataset-card-validation) for valid categories.
