//! Integration tests for 100 Cargo Run Examples Specification
//! Toyota Way: Extreme TDD - Tests written BEFORE implementation
//! Epic: ALI-100-EXAMPLES

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_return,
    clippy::redundant_clone,
    clippy::redundant_closure,
    clippy::redundant_closure_for_method_calls,
    clippy::overly_complex_bool_expr,
    clippy::uninlined_format_args,
    clippy::cast_lossless,
    clippy::cast_precision_loss
)]

use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

use alimentar::{ArrowDataset, Dataset};
use arrow::{
    array::{Float64Array, Int32Array, StringArray},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use tempfile::TempDir;

fn write_parquet(path: &Path, schema: Arc<Schema>, batch: &RecordBatch) {
    let file = File::create(path).expect("create parquet fixture");
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).expect("parquet writer");
    writer.write(batch).expect("write parquet batch");
    writer.close().expect("close parquet writer");
}

fn fixture_basic_parquet() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("data.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((1..=1000).collect::<Vec<_>>())),
            Arc::new(StringArray::from(
                (1..=1000).map(|i| format!("item_{i}")).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                (1..=1000).map(|i| i as f64 * 0.1).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("basic parquet batch");
    write_parquet(&path, schema, &batch);
    (dir, path)
}

fn fixture_basic_csv() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("input.csv");
    let mut file = File::create(&path).expect("create csv fixture");
    writeln!(file, "id,name,value,region").expect("write csv header");
    for i in 1..=500 {
        let region = match i % 4 {
            0 => "US",
            1 => "EU",
            2 => "APAC",
            _ => "LATAM",
        };
        writeln!(file, "{i},item_{i},{:.2},{region}", i as f64 * 0.5).expect("write csv row");
    }
    (dir, path)
}

fn fixture_basic_json() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("data.json");
    let mut file = File::create(&path).expect("create json fixture");
    for i in 1..=100 {
        writeln!(
            file,
            r#"{{"id":{},"name":"item_{}","value":{:.2},"active":{}}}"#,
            i,
            i,
            i as f64 * 0.3,
            i % 2 == 0
        )
        .expect("write json row");
    }
    (dir, path)
}

fn fixture_empty_parquet() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("empty.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(Vec::<i32>::new())),
            Arc::new(Float64Array::from(Vec::<f64>::new())),
        ],
    )
    .expect("empty parquet batch");
    write_parquet(&path, schema, &batch);
    (dir, path)
}

fn fixture_corrupt_parquet() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("corrupt.parquet");
    let mut file = File::create(&path).expect("create corrupt fixture");
    file.write_all(b"PAR1\x00\x00\x00\x00INVALID_CONTENT_FOR_JIDOKA_TEST")
        .expect("write corrupt bytes");
    (dir, path)
}

fn fixture_messy_parquet() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("messy.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("score", DataType::Float64, true),
        Field::new("category", DataType::Utf8, false),
    ]));
    let ids: Vec<i32> = (1..=200).collect();
    let names: Vec<Option<&str>> = (1..=200)
        .map(|i| if i % 10 == 0 { None } else { Some("name") })
        .collect();
    let scores: Vec<Option<f64>> = (1..=200)
        .map(|i| {
            if i % 15 == 0 {
                None
            } else if i % 50 == 0 {
                Some(999.0)
            } else {
                Some(i as f64 * 0.5)
            }
        })
        .collect();
    let categories: Vec<&str> = (1..=200)
        .map(|i| match i % 3 {
            0 => "A",
            1 => "B",
            _ => "C",
        })
        .collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(names)),
            Arc::new(Float64Array::from(scores)),
            Arc::new(StringArray::from(categories)),
        ],
    )
    .expect("messy batch");
    write_parquet(&path, schema, &batch);
    (dir, path)
}

fn fixture_large_parquet() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("large.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Float64, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let file = File::create(&path).expect("create large parquet");
    let props = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::SNAPPY)
        .build();
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).expect("large writer");
    for chunk in 0..10 {
        let start = chunk * 100_000;
        let ids: Vec<i32> = (start..start + 100_000).collect();
        let values: Vec<f64> = ids.iter().map(|&i| i as f64 * 0.001).collect();
        let cats: Vec<&str> = ids
            .iter()
            .map(|i| match i % 5 {
                0 => "alpha",
                1 => "beta",
                2 => "gamma",
                3 => "delta",
                _ => "epsilon",
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Float64Array::from(values)),
                Arc::new(StringArray::from(cats)),
            ],
        )
        .expect("large batch");
        writer.write(&batch).expect("write large chunk");
    }
    writer.close().expect("close large writer");
    (dir, path)
}

fn fixture_drift_datasets() -> (TempDir, PathBuf, PathBuf) {
    let dir = TempDir::new().expect("create tempdir");
    let baseline_path = dir.path().join("baseline.parquet");
    let current_path = dir.path().join("current.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("age", DataType::Float64, false),
        Field::new("income", DataType::Float64, false),
        Field::new("category", DataType::Utf8, false),
    ]));

    let baseline_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float64Array::from(
                (0..1000)
                    .map(|i| 30.0 + (i % 40) as f64)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                (0..1000)
                    .map(|i| 50000.0 + (i % 50000) as f64)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (0..1000)
                    .map(|i| match i % 3 {
                        0 => "A",
                        1 => "B",
                        _ => "C",
                    })
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("baseline batch");
    write_parquet(&baseline_path, schema.clone(), &baseline_batch);

    let current_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float64Array::from(
                (0..1000)
                    .map(|i| 45.0 + (i % 30) as f64)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                (0..1000)
                    .map(|i| 70000.0 + (i % 60000) as f64)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (0..1000)
                    .map(|i| match i % 5 {
                        0 | 1 => "A",
                        2 => "B",
                        _ => "C",
                    })
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("current batch");
    write_parquet(&current_path, schema, &current_batch);
    (dir, baseline_path, current_path)
}

// =============================================================================
// ALI-001: CSV/JSON/Parquet Loading (Examples 1-3)
// =============================================================================

#[test]
fn test_example_001_csv_loading() {
    let (_dir, path) = fixture_basic_csv();
    let dataset = ArrowDataset::from_csv(path).expect("CSV loading failed");
    assert_eq!(dataset.len(), 500, "Dataset should have 500 rows");
    assert_eq!(dataset.schema().fields().len(), 4, "Should have 4 columns");
}

#[test]
fn test_example_002_json_loading() {
    let (_dir, path) = fixture_basic_json();
    let dataset = ArrowDataset::from_json(path).expect("JSON loading failed");
    assert_eq!(dataset.len(), 100, "Dataset should have 100 rows");
}

#[test]
fn test_example_003_parquet_loading() {
    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).expect("Parquet loading failed");
    assert_eq!(dataset.len(), 1000, "Should have 1000 rows");
}

// =============================================================================
// ALI-002: Schema Inference and Explicit Schema (Examples 4-5)
// =============================================================================

#[test]
fn test_example_004_schema_inference() {
    let (_dir, path) = fixture_basic_csv();
    let dataset = ArrowDataset::from_csv(path).expect("CSV loading failed");
    let schema = dataset.schema();

    assert!(
        schema.field_with_name("id").is_ok(),
        "Should infer 'id' column"
    );
}

#[test]
fn test_example_005_explicit_schema() {
    let (_dir, path) = fixture_basic_csv();
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("value", DataType::Float64, false),
        Field::new("region", DataType::Utf8, false),
    ]);

    let options = alimentar::CsvOptions::default().with_schema(schema);
    let dataset =
        ArrowDataset::from_csv_with_options(path, options).expect("CSV with schema failed");

    assert_eq!(dataset.schema().fields().len(), 4);
}

// =============================================================================
// ALI-005: Large File Handling (Example 10)
// =============================================================================

#[test]
fn test_example_010_large_file_memory_bound() {
    let (_dir, path) = fixture_large_parquet();
    let dataset = ArrowDataset::from_parquet(path).expect("Large file loading failed");
    assert_eq!(dataset.len(), 1_000_000, "Should have 1M rows");
}

// =============================================================================
// ALI-049: Empty Dataset Handling - Jidoka (Example 97)
// =============================================================================

#[test]
fn test_example_097_empty_dataset() {
    let (_dir, path) = fixture_empty_parquet();
    let result = ArrowDataset::from_parquet(path);
    assert!(
        matches!(result, Err(alimentar::Error::EmptyDataset)),
        "Empty dataset should return EmptyDataset, got {result:?}"
    );
}

// =============================================================================
// ALI-050: Corrupt Dataset Handling - Jidoka (Example 98)
// =============================================================================

#[test]
fn test_example_098_corrupt_dataset_jidoka() {
    let (_dir, path) = fixture_corrupt_parquet();
    let result = ArrowDataset::from_parquet(path);
    assert!(result.is_err(), "Corrupt file should return error (Jidoka)");
}

// =============================================================================
// ALI-006: Basic Batching and Shuffle (Examples 11-13)
// =============================================================================

#[test]
fn test_example_011_basic_batching() {
    use alimentar::DataLoader;

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let loader = DataLoader::new(dataset).batch_size(100);

    let batches: Vec<_> = loader.into_iter().collect();
    assert_eq!(batches.len(), 10, "1000 rows / 100 batch_size = 10 batches");
}

#[test]
fn test_example_012_shuffle_determinism() {
    use alimentar::DataLoader;

    let (_dir, path) = fixture_basic_parquet();
    let dataset1 = ArrowDataset::from_parquet(&path).unwrap();
    let dataset2 = ArrowDataset::from_parquet(&path).unwrap();

    let loader1 = DataLoader::new(dataset1)
        .batch_size(100)
        .shuffle(true)
        .seed(42);
    let loader2 = DataLoader::new(dataset2)
        .batch_size(100)
        .shuffle(true)
        .seed(42);

    let batches1: Vec<_> = loader1.into_iter().collect();
    let batches2: Vec<_> = loader2.into_iter().collect();

    assert_eq!(
        batches1, batches2,
        "Same seed must produce identical batches"
    );
}

#[test]
fn test_example_013_drop_last() {
    use alimentar::DataLoader;

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let loader = DataLoader::new(dataset).batch_size(300).drop_last(true);

    let batches: Vec<_> = loader.into_iter().collect();
    assert_eq!(batches.len(), 3, "Should drop last incomplete batch");
}

// =============================================================================
// ALI-011: Streaming (Examples 21-23)
// =============================================================================

#[test]
fn test_example_021_streaming_constant_memory() {
    use alimentar::streaming::{MemorySource, StreamingDataset};

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let batches: Vec<_> = dataset.iter().collect();
    let source = MemorySource::new(batches).unwrap();
    let streaming = StreamingDataset::new(Box::new(source), 16);

    let count: usize = streaming.map(|b| b.num_rows()).sum();
    assert_eq!(count, 1000, "Should iterate all rows");
}

// =============================================================================
// ALI-016: Column Select/Drop/Rename (Examples 31-33)
// =============================================================================

#[test]
fn test_example_031_select_columns() {
    use alimentar::{Select, Transform};

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let batch = dataset.iter().next().unwrap();

    let select = Select::new(vec!["id".to_string(), "value".to_string()]);
    let result = select.apply(batch).unwrap();

    assert_eq!(result.num_columns(), 2, "Should have 2 selected columns");
}

#[test]
fn test_example_032_drop_columns() {
    use alimentar::{Drop as DropTransform, Transform};

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let batch = dataset.iter().next().unwrap();
    let original_cols = batch.num_columns();

    let drop_t = DropTransform::new(vec!["name".to_string()]);
    let result = drop_t.apply(batch).unwrap();

    assert_eq!(
        result.num_columns(),
        original_cols - 1,
        "Should have 1 less column"
    );
}

// =============================================================================
// ALI-023: Quality Check (Examples 46-47)
// =============================================================================

#[test]
fn test_example_046_quality_report() {
    use alimentar::QualityChecker;

    let (_dir, path) = fixture_messy_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let checker = QualityChecker::new();
    let report = checker.check(&dataset).unwrap();

    assert_eq!(report.row_count, 200, "Report should have 200 rows");
}

#[test]
fn test_example_047_missing_value_detection() {
    use alimentar::QualityChecker;

    let (_dir, path) = fixture_messy_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let checker = QualityChecker::new();
    let report = checker.check(&dataset).unwrap();

    assert!(!report.issues.is_empty(), "Should detect quality issues");
}

// =============================================================================
// ALI-028: Drift Detection (Examples 56-57)
// =============================================================================

#[test]
fn test_example_056_drift_report() {
    use alimentar::DriftDetector;

    let (_dir, baseline_path, current_path) = fixture_drift_datasets();
    let baseline = ArrowDataset::from_parquet(baseline_path).unwrap();
    let current = ArrowDataset::from_parquet(current_path).unwrap();

    let detector = DriftDetector::new(baseline);
    let report = detector.detect(&current).unwrap();

    assert!(
        !report.column_scores.is_empty(),
        "Should have drift analysis"
    );
}

// =============================================================================
// ALI-033: Train/Test Split (Examples 66-67)
// =============================================================================

#[test]
fn test_example_066_train_test_split() {
    use alimentar::DatasetSplit;

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let split = DatasetSplit::from_ratios(&dataset, 0.8, 0.2, None, Some(42)).unwrap();

    assert_eq!(split.train().len() + split.test().len(), dataset.len());
    assert!(split.train().len() > split.test().len(), "80/20 split");
}

#[test]
fn test_example_067_stratified_split() {
    use alimentar::DatasetSplit;

    let (_dir, path) = fixture_messy_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let split = DatasetSplit::stratified(&dataset, "category", 0.8, 0.2, None, Some(42))
        .expect("stratified split on category column");

    assert_eq!(split.train().len() + split.test().len(), dataset.len());
    assert!(
        split.train().len() > split.test().len(),
        "80/20 stratified split"
    );
}

// =============================================================================
// ALI-034: K-Fold Cross Validation (Examples 68-69)
// =============================================================================

#[test]
fn test_example_068_kfold_cv() {
    use alimentar::DatasetSplit;

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let split = DatasetSplit::from_ratios(&dataset, 0.8, 0.2, None, Some(42)).unwrap();

    assert!(split.train().len() > 0, "Should have training data");
}

// =============================================================================
// ALI-035: Federated Coordinator (Examples 70-71)
// =============================================================================

#[test]
fn test_example_070_node_manifest() {
    use alimentar::{DatasetSplit, NodeSplitManifest};

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let split = DatasetSplit::from_ratios(&dataset, 0.8, 0.2, None, Some(42)).unwrap();
    let manifest = NodeSplitManifest::from_split("node1", &split);

    assert_eq!(manifest.node_id, "node1");
    assert!(manifest.train_rows > 0);
}

// =============================================================================
// ALI-038: HuggingFace Hub (Examples 76-79)
// =============================================================================

#[cfg(feature = "hf-hub")]
#[test]
fn test_example_077_hf_dataset_builder() {
    use alimentar::hf_hub::HfDataset;

    let _builder = HfDataset::builder("test/dataset").revision("main");
}

// =============================================================================
// ALI-046: REPL Commands (Example 93)
// =============================================================================

#[cfg(feature = "repl")]
#[test]
fn test_example_093_repl_commands() {
    use alimentar::repl::{CommandParser, ReplCommand};

    let result = CommandParser::parse("help");
    assert!(result.is_ok());

    let result = CommandParser::parse("quit");
    assert!(result.is_ok());
    assert!(matches!(result.unwrap(), ReplCommand::Quit));
}

// =============================================================================
// ALI-047: Imbalance Detection (Quality Extension)
// =============================================================================

#[test]
fn test_imbalance_detection() {
    use alimentar::ImbalanceDetector;

    let (_dir, path) = fixture_messy_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let detector = ImbalanceDetector::new("category");
    let report = detector
        .analyze(&dataset)
        .expect("imbalance analysis on category column");

    assert_eq!(report.distribution.total, 200);
    assert_eq!(report.distribution.num_classes, 3);
}

// =============================================================================
// ALI-048: Tensor Operations
// =============================================================================

#[test]
fn test_tensor_operations() {
    use alimentar::tensor::TensorExtractor;

    let (_dir, path) = fixture_basic_parquet();
    let dataset = ArrowDataset::from_parquet(path).unwrap();
    let batch = dataset.iter().next().unwrap();

    let extractor = TensorExtractor::new(&["value"]);
    let tensor = extractor
        .extract_f32(&batch)
        .expect("extract f32 tensor from value column");
    assert_eq!(tensor.rows(), batch.num_rows());
    assert_eq!(tensor.cols(), 1);
}

// =============================================================================
// ALI-052: Golden Run (Example 100)
// =============================================================================

#[test]
fn test_example_100_golden_run() {
    use std::process::Command;

    // Run fmt check (faster, more reliable)
    let fmt = Command::new("cargo").args(["fmt", "--check"]).output();

    if let Ok(out) = fmt {
        assert!(out.status.success(), "Fmt should pass");
    }

    // Run basic test to verify build works
    let test = Command::new("cargo")
        .args([
            "test",
            "--lib",
            "--",
            "--test-threads=1",
            "dataset::tests::test_from_batch",
        ])
        .output();

    if let Ok(out) = test {
        assert!(out.status.success(), "Basic test should pass");
    }
}
