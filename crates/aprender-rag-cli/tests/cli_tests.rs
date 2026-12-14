//! CLI Integration Tests (EXTREME TDD - RED Phase)
//!
//! These tests define the expected behavior BEFORE implementation.

// APR-MONO §S #1976: workspace `.clippy.toml` disallowed-methods now applies; allow
// unwrap() in this integration-test crate per aprender-core convention.
#![allow(clippy::disallowed_methods)]

use assert_cmd::Command;
use predicates::prelude::*;
use std::fs;
use tempfile::TempDir;

/// Helper to get CLI command
fn cli() -> Command {
    Command::cargo_bin("aprender-rag").unwrap()
}

// ============================================================================
// INFO COMMAND TESTS
// ============================================================================

#[test]
fn test_info_shows_version() {
    cli()
        .arg("info")
        .assert()
        .success()
        .stdout(predicate::str::contains("Trueno-RAG Pipeline"))
        .stdout(predicate::str::contains("Version:"));
}

#[test]
fn test_info_shows_components() {
    cli()
        .arg("info")
        .assert()
        .success()
        .stdout(predicate::str::contains("Chunkers:"))
        .stdout(predicate::str::contains("Embedders:"))
        .stdout(predicate::str::contains("TF-IDF"));
}

// ============================================================================
// DEMO COMMAND TESTS
// ============================================================================

#[test]
fn test_demo_default_query() {
    cli()
        .arg("demo")
        .assert()
        .success()
        .stdout(predicate::str::contains("Trueno-RAG Demo"))
        .stdout(predicate::str::contains("Indexed"))
        .stdout(predicate::str::contains("Results"));
}

#[test]
fn test_demo_custom_query() {
    cli()
        .args(["demo", "--query", "What is deep learning?"])
        .assert()
        .success()
        .stdout(predicate::str::contains("What is deep learning?"));
}

#[test]
fn test_demo_custom_top_k() {
    cli()
        .args(["demo", "--top-k", "2"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Results (2)").or(predicate::str::contains("Results (")));
}

#[test]
fn test_demo_shows_citations() {
    cli()
        .arg("demo")
        .assert()
        .success()
        .stdout(predicate::str::contains("Citations:"));
}

// ============================================================================
// INDEX COMMAND TESTS
// ============================================================================

#[test]
fn test_index_single_file() {
    let tmp = TempDir::new().unwrap();
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "This is a test document about machine learning.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Indexed"));

    // Verify index was created
    assert!(index_path.exists(), "Index directory should be created");
}

#[test]
fn test_index_directory() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(docs_dir.join("doc1.txt"), "First document about AI.").unwrap();
    fs::write(docs_dir.join("doc2.txt"), "Second document about ML.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("2 documents"));
}

#[test]
fn test_index_with_chunk_size() {
    let tmp = TempDir::new().unwrap();
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "A ".repeat(500)).unwrap(); // Long document

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--chunk-size",
            "100",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("chunks"));
}

#[test]
fn test_index_nonexistent_path_fails() {
    cli()
        .args([
            "index",
            "--path",
            "/nonexistent/path",
            "--output",
            "/tmp/out",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found").or(predicate::str::contains("No such file")));
}

// ============================================================================
// QUERY COMMAND TESTS
// ============================================================================

#[test]
fn test_query_requires_index() {
    let tmp = TempDir::new().unwrap();
    let index_path = tmp.path().join("nonexistent_index");

    cli()
        .args([
            "query",
            "test query",
            "--index",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("index").or(predicate::str::contains("not found")));
}

#[test]
fn test_query_with_index() {
    let tmp = TempDir::new().unwrap();

    // First, create an index
    let doc_path = tmp.path().join("test.txt");
    fs::write(
        &doc_path,
        "Machine learning is a field of artificial intelligence.",
    )
    .unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // Now query
    cli()
        .args([
            "query",
            "What is machine learning?",
            "--index",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Results"));
}

#[test]
fn test_query_json_output() {
    let tmp = TempDir::new().unwrap();

    // Create index
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "Test document content.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // Query with JSON output
    cli()
        .args([
            "query",
            "test",
            "--index",
            index_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("{").and(predicate::str::contains("}")));
}

#[test]
fn test_query_top_k() {
    let tmp = TempDir::new().unwrap();

    // Create index with multiple docs
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();
    for i in 0..5 {
        fs::write(
            docs_dir.join(format!("doc{i}.txt")),
            format!("Document {i} content."),
        )
        .unwrap();
    }

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // Query with limited results
    cli()
        .args([
            "query",
            "document",
            "--index",
            index_path.to_str().unwrap(),
            "--top-k",
            "2",
        ])
        .assert()
        .success();
}

// ============================================================================
// TRANSCRIBE COMMAND TESTS
// ============================================================================

#[test]
fn test_transcribe_dry_run_no_media() {
    let tmp = TempDir::new().unwrap();
    // Empty directory — no media files
    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("No media files found"));
}

#[test]
fn test_transcribe_dry_run_with_media() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.mp4"), b"").unwrap();
    fs::write(tmp.path().join("talk.wav"), b"").unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("2 media files"))
        .stdout(predicate::str::contains("2 need transcription"))
        .stdout(predicate::str::contains("lecture.mp4"))
        .stdout(predicate::str::contains("talk.wav"));
}

#[test]
fn test_transcribe_skips_existing_sidecars() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.mp4"), b"").unwrap();
    fs::write(
        tmp.path().join("lecture.srt"),
        "1\n00:00:01,000 --> 00:00:05,000\nHello.\n",
    )
    .unwrap();
    fs::write(tmp.path().join("talk.wav"), b"").unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("1 with .srt/.vtt"))
        .stdout(predicate::str::contains("1 need transcription"))
        .stdout(predicate::str::contains("talk.wav"));
}

#[test]
fn test_transcribe_all_have_sidecars() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.mp4"), b"").unwrap();
    fs::write(
        tmp.path().join("lecture.srt"),
        "1\n00:00:01,000 --> 00:00:05,000\nHello.\n",
    )
    .unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Nothing to do"));
}

#[test]
fn test_transcribe_nonexistent_path() {
    cli()
        .args(["transcribe", "--path", "/nonexistent/path", "--dry-run"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found"));
}

#[test]
fn test_transcribe_help() {
    cli()
        .args(["transcribe", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Batch transcribe"));
}

#[test]
fn test_transcribe_backend_flag() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.wav"), b"").unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--backend",
            "gpu",
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("1 media files"));
}

#[test]
fn test_index_with_manifest() {
    let tmp = TempDir::new().unwrap();
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "This is a test document about machine learning.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--manifest",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Manifest saved to"));

    // Verify manifest file was created
    let manifest_file = index_path.join("manifest.json");
    assert!(manifest_file.exists(), "Manifest file should exist");

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_file).unwrap()).unwrap();
    assert_eq!(manifest["file_count"], 1);
    assert!(manifest["chunk_count"].as_u64().unwrap() >= 1);
    assert!(manifest["files"].is_array());
}

#[test]
#[cfg(feature = "sqlite")]
fn test_index_with_sqlite_flag() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(
        docs_dir.join("doc1.txt"),
        "First document about Rust programming.",
    )
    .unwrap();
    fs::write(
        docs_dir.join("doc2.txt"),
        "Second document about Python scripting.",
    )
    .unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--sqlite",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("SQLite index saved to"))
        .stdout(predicate::str::contains("2 docs"));

    // Verify both index.json and index.sqlite exist
    assert!(index_path.join("index.json").exists());
    assert!(index_path.join("index.sqlite").exists());
}

#[test]
#[cfg(feature = "sqlite")]
fn test_index_sqlite_with_dedup() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(docs_dir.join("a.txt"), "Identical content here.").unwrap();
    fs::write(docs_dir.join("b.txt"), "Identical content here.").unwrap(); // duplicate
    fs::write(docs_dir.join("c.txt"), "Unique content about SIMD.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--sqlite",
            "--dedup",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("SQLite index saved to"));

    assert!(index_path.join("index.sqlite").exists());
}

#[test]
fn test_index_parallel_jobs() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(docs_dir.join("doc1.txt"), "First document about AI.").unwrap();
    fs::write(docs_dir.join("doc2.txt"), "Second document about ML.").unwrap();
    fs::write(docs_dir.join("doc3.txt"), "Third document about NLP.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--jobs",
            "2",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Loading with 2 parallel jobs"))
        .stdout(predicate::str::contains("3 documents"));
}

// ============================================================================
// HELP AND VERSION TESTS
// ============================================================================

#[test]
fn test_help() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Pure-Rust RAG pipeline CLI"));
}

#[test]
fn test_version() {
    cli()
        .arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains("aprender-rag"));
}

#[test]
fn test_subcommand_help() {
    cli()
        .args(["index", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Index documents"));
}

// ============================================================================
// ASSET TABLE & CITES TABLE TESTS (#8446)
// ============================================================================

#[test]
fn test_index_populates_asset_table_with_relative_sources_and_valid_chunk_asset_ids() {
    let tmp = TempDir::new().expect("tempdir");
    let docs_dir = tmp.path().join("corpus");
    let sub_dir = docs_dir.join("nested");
    fs::create_dir_all(&sub_dir).expect("mkdir");
    fs::write(docs_dir.join("alpha.txt"), "Alpha document about Rust.").expect("write alpha");
    fs::write(
        sub_dir.join("beta.md"),
        "# Beta\n\nBeta document about RAG.",
    )
    .expect("write beta");

    let index_dir = tmp.path().join("index");
    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().expect("utf8 docs_dir"),
            "--output",
            index_dir.to_str().expect("utf8 index_dir"),
            "--recursive",
            "--root-id",
            "my-corpus",
        ])
        .assert()
        .success();

    let raw = fs::read_to_string(index_dir.join("index.json")).expect("read index.json");
    let idx: serde_json::Value = serde_json::from_str(&raw).expect("parse index.json");
    let assets = idx["assets"].as_array().expect("assets table present");
    assert_eq!(assets.len(), 2, "one asset row per unique source file");

    let mut asset_ids = std::collections::HashSet::new();
    let mut sources = Vec::new();
    for asset in assets {
        let aid = asset["asset_id"].as_str().expect("asset_id string");
        let sha = asset["sha256"].as_str().expect("sha256 string");
        let kind = asset["kind"].as_str().expect("kind string");
        let source = asset["source"].as_str().expect("source string");
        assert!(!aid.is_empty());
        assert_eq!(sha.len(), 64, "sha256 hex digest length");
        assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(!kind.is_empty());
        assert!(
            !std::path::Path::new(source).is_absolute() && !source.starts_with('/'),
            "asset source must never be absolute: {source}"
        );
        assert!(
            source.starts_with("my-corpus/"),
            "expected root_id prefix: {source}"
        );
        asset_ids.insert(aid.to_string());
        sources.push(source.to_string());
    }
    assert!(sources.contains(&"my-corpus/alpha.txt".to_string()));
    assert!(sources.contains(&"my-corpus/nested/beta.md".to_string()));

    let chunks = idx["chunks"].as_array().expect("chunks array");
    assert!(!chunks.is_empty());
    for chunk in chunks {
        let cid = chunk["asset_id"].as_str().expect("chunk carries asset_id");
        assert!(
            asset_ids.contains(cid),
            "chunk asset_id {cid} missing from asset table"
        );
    }
    assert!(idx["cites"].is_array(), "cites table present");
}

#[test]
fn test_index_rebuild_has_no_orphan_chunks() {
    let tmp = TempDir::new().expect("tempdir");
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).expect("mkdir");
    fs::write(docs_dir.join("one.txt"), "First file version one.").expect("write one");

    let index_dir = tmp.path().join("index");
    let docs_str = docs_dir.to_str().expect("utf8");
    let idx_str = index_dir.to_str().expect("utf8");

    cli()
        .args(["index", "--path", docs_str, "--output", idx_str])
        .assert()
        .success();

    fs::remove_file(docs_dir.join("one.txt")).expect("remove one");
    fs::write(docs_dir.join("two.txt"), "Second file rebuilt index.").expect("write two");

    cli()
        .args(["index", "--path", docs_str, "--output", idx_str])
        .assert()
        .success();

    let raw = fs::read_to_string(index_dir.join("index.json")).expect("read rebuilt index");
    let idx: serde_json::Value = serde_json::from_str(&raw).expect("parse rebuilt index");
    let assets = idx["assets"].as_array().expect("assets");
    assert_eq!(assets.len(), 1);
    let aid = assets[0]["asset_id"].as_str().expect("asset_id");
    assert_eq!(assets[0]["source"].as_str(), Some("docs/two.txt"));
    let chunks = idx["chunks"].as_array().expect("chunks");
    assert!(!chunks.is_empty());
    for c in chunks {
        assert_eq!(c["asset_id"].as_str(), Some(aid));
    }
}

#[test]
fn test_index_rejects_absolute_root_id() {
    let tmp = TempDir::new().expect("tempdir");
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).expect("mkdir");
    fs::write(docs_dir.join("a.txt"), "hello world").expect("write");

    let index_dir = tmp.path().join("index");
    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().expect("utf8"),
            "--output",
            index_dir.to_str().expect("utf8"),
            "--root-id",
            "/abs/forbidden",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Absolute").or(predicate::str::contains("absolute")));
}

#[test]
fn test_index_dedup_by_sha256_produces_one_asset_row() {
    let tmp = TempDir::new().expect("tempdir");
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).expect("mkdir");
    fs::write(docs_dir.join("a.txt"), "identical content for sha256 dedup").expect("write a");
    fs::write(docs_dir.join("b.txt"), "identical content for sha256 dedup").expect("write b");

    let index_dir = tmp.path().join("index");
    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().expect("utf8"),
            "--output",
            index_dir.to_str().expect("utf8"),
            "--dedup",
        ])
        .assert()
        .success();

    let raw = fs::read_to_string(index_dir.join("index.json")).expect("read index.json");
    let idx: serde_json::Value = serde_json::from_str(&raw).expect("parse index.json");
    let assets = idx["assets"].as_array().expect("assets");
    assert_eq!(assets.len(), 1, "same sha256 produces one asset row");
    let chunks = idx["chunks"].as_array().expect("chunks");
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0]["asset_id"], assets[0]["asset_id"]);
}

fn empty_persisted_index() -> aprender_rag_cli::PersistedIndex {
    let mut idx = aprender_rag_cli::PersistedIndex::default();
    idx.dimension = 4;
    idx.embedder_type = "tfidf".into();
    idx
}

fn index_asset_chunks_dedup(
    idx: &mut aprender_rag_cli::PersistedIndex,
    asset: aprender_rag_cli::AssetRow,
    contents: &[&str],
) -> anyhow::Result<bool> {
    let id = idx.upsert_asset(asset)?;
    if idx.chunks.iter().any(|c| c.asset_id == id) {
        return Ok(false);
    }
    for &s in contents {
        let mut c = aprender_rag_cli::PersistedChunk::default();
        c.content = s.into();
        c.asset_id = id.clone();
        idx.chunks.push(c);
        idx.embeddings.push(vec![0.0; idx.dimension]);
    }
    Ok(true)
}

#[test]
fn asset_index_twice_same_sha_produces_one_row_without_duplicating_chunks() {
    let mut idx = empty_persisted_index();
    let sha = "a".repeat(64);
    let asset = aprender_rag_cli::AssetRow {
        asset_id: sha.clone(),
        sha256: sha,
        kind: "text".to_string(),
        source: "docs/note.txt".to_string(),
    };
    assert!(
        index_asset_chunks_dedup(&mut idx, asset.clone(), &["unique text content"])
            .expect("first index")
    );
    assert!(
        !index_asset_chunks_dedup(&mut idx, asset, &["unique text content"])
            .expect("second index with same sha"),
        "second index of same sha should deduplicate"
    );
    assert_eq!(idx.assets.len(), 1);
    assert_eq!((idx.chunks.len(), idx.embeddings.len()), (1, 1));
    idx.validate().expect("valid index");
}

#[test]
fn asset_rejects_absolute_and_traversal_sources() {
    for bad in [
        "/etc/passwd",
        "\\\\server\\share",
        "C:\\docs\\a.txt",
        "file:///a.txt",
        "../escape.txt",
    ] {
        assert!(
            aprender_rag_cli::validate_asset_source(bad).is_err(),
            "expected refusal for {bad}"
        );
    }
    assert!(aprender_rag_cli::format_asset_source("/abs", std::path::Path::new("a.txt")).is_err());
    assert!(
        aprender_rag_cli::format_asset_source("docs", std::path::Path::new("/abs/a.txt")).is_err()
    );
    assert!(
        aprender_rag_cli::format_asset_source("docs", std::path::Path::new("../a.txt")).is_err()
    );
    assert_eq!(
        aprender_rag_cli::format_asset_source("docs", std::path::Path::new("sub/a.txt"))
            .expect("valid"),
        "docs/sub/a.txt"
    );
}

#[test]
fn validate_rejects_chunk_without_valid_asset() {
    let mut idx = empty_persisted_index();
    let mut orphan = aprender_rag_cli::PersistedChunk::default();
    orphan.content = "orphan".into();
    orphan.source = Some("docs/a.txt".into());
    idx.chunks.push(orphan);
    idx.embeddings.push(vec![0.0; 4]);
    let err = idx
        .validate()
        .expect_err("orphan chunk must fail validation");
    assert!(err.to_string().contains("asset"), "{err}");
}

#[test]
fn cites_table_edge_cases_in_persisted_index() {
    let mut idx = empty_persisted_index();
    let sha_a = "1".repeat(64);
    let sha_b = "2".repeat(64);
    let sha_ext = "3".repeat(64);
    let sha_missing = "4".repeat(64);

    idx.upsert_asset(aprender_rag_cli::AssetRow {
        asset_id: sha_a.clone(),
        sha256: sha_a.clone(),
        kind: "markdown".to_string(),
        source: "docs/a.md".to_string(),
    })
    .expect("asset a");
    idx.upsert_asset(aprender_rag_cli::AssetRow {
        asset_id: sha_b.clone(),
        sha256: sha_b.clone(),
        kind: "markdown".to_string(),
        source: "docs/b.md".to_string(),
    })
    .expect("asset b");

    // Cite another asset without re-indexing its text (chunks remain 0).
    assert!(idx.add_cite(&sha_a, &sha_b).expect("cite b"));
    assert_eq!(idx.chunks.len(), 0);
    // Cite an external sha without indexing its text.
    assert!(idx.add_cite(&sha_a, &sha_ext).expect("cite ext"));
    // Duplicate cite deduplicates cleanly.
    assert!(!idx.add_cite(&sha_a, &sha_b).expect("dedup cite"));
    assert_eq!(idx.cites.len(), 2);
    assert_eq!(idx.cites[1].cited_sha256, sha_ext);

    // Self-cite rejected.
    assert!(idx.add_cite(&sha_a, &sha_a).is_err());
    // Missing citing sha rejected.
    assert!(idx.add_cite(&sha_missing, &sha_b).is_err());
    // Malformed sha rejected.
    assert!(idx.add_cite("not-a-sha", &sha_b).is_err());
    assert!(idx.add_cite(&sha_a, "short").is_err());

    idx.validate().expect("cites valid");
}
